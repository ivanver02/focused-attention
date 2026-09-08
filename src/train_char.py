"""
train_char.py
=============
Self-contained character-level GPT trainer for the *focused attention* study.
Covers the fast Tier-A campaigns (minGPT- and nanoGPT-shaped models on
Tiny Shakespeare). One process trains ONE (mode, p, fold, seed) run and writes
a single JSON record, so a whole sweep is a SLURM array over run indices.

Design goals for the revision:
  * FlashAttention path for every p and both families (see lp_attention.py).
  * Contiguous k-fold cross-validation (same folds across all p -> paired stats).
  * Multiple seeds per fold to raise statistical power (reviewer R1-3).
  * Records attention entropy on a held-out batch (reviewer R2-4 / theory).
  * bf16 autocast, deterministic seeding, full validation-history logging.

Usage (single run):
  python src/train_char.py --arch nanogpt --mode qk --p 4 --fold 0 --seed 0 \
      --data tinyshakespeare.txt --out runs/

Grid is enumerated by src/enumerate_runs.py so the array job stays trivial.
"""

import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lp_attention import build_attention

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

class Block(nn.Module):
    def __init__(self, d_model, n_head, kind, p, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = build_attention(kind, d_model, n_head, p=p, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(),
            nn.Linear(4 * d_model, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab, block_size, n_layer, n_head, d_model,
                 kind, p, dropout):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, kind, p, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok(idx) + self.pos(pos)[None])
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1))
        return logits, loss


# --------------------------------------------------------------------------- #
# Data: contiguous k-fold split of a single character stream
# --------------------------------------------------------------------------- #

def load_folds(path, k, fold):
    text = open(path, "r", encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    n = len(data)
    bounds = [round(i * n / k) for i in range(k + 1)]
    val = data[bounds[fold]:bounds[fold + 1]]
    train = np.concatenate([data[:bounds[fold]], data[bounds[fold + 1]:]])
    return train, val, len(chars)


def get_batch(data, block_size, batch_size, device, gen):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + block_size]) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size]) for i in ix])
    return x.to(device), y.to(device)


# --------------------------------------------------------------------------- #
# Attention-entropy probe (theory / R2-4): mean softmax entropy on one batch
# --------------------------------------------------------------------------- #

@torch.no_grad()
def attention_entropy(model, data, cfg, device, gen):
    """Mean per-query attention entropy (nats) averaged over heads/layers.

    Uses an eager recomputation on a single batch so it does not perturb the
    Flash training path. Only meant as a diagnostic, not a training signal.
    """
    x, _ = get_batch(data, cfg["block_size"], 8, device, gen)
    ents = []
    h = model.drop(model.tok(x) + model.pos(torch.arange(x.size(1), device=device))[None])
    for blk in model.blocks:
        a = blk.attn
        z = blk.ln1(h)
        B, T, C = z.shape
        qkv = a.qkv(z).split(a.d_model, dim=2)
        q, k, _ = (t.view(B, T, a.n_head, a.d_k).transpose(1, 2) for t in qkv)
        if getattr(a, "mode", "qk") == "qk":
            from lp_attention import lp_normalize
            q = lp_normalize(q, a.p) * a.alpha().view(1, a.n_head, 1, 1)
            k = lp_normalize(k, a.p)
            logits = q @ k.transpose(-1, -2)
        else:
            logits = (q @ k.transpose(-1, -2)) * (a.d_k ** (-1.0 / a.p))
        mask = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))
        logits = logits.masked_fill(~mask, float("-inf"))
        att = torch.softmax(logits, dim=-1)
        ent = -(att * torch.log(att.clamp_min(1e-12))).sum(-1)  # (B,H,T)
        ents.append(ent.mean().item())
        h = blk(h)
    return float(np.mean(ents))


# --------------------------------------------------------------------------- #
# Train one run
# --------------------------------------------------------------------------- #

ARCHES = {
    "mingpt":  dict(n_layer=6, n_head=6, d_model=192, block_size=128,
                    batch_size=64, lr=3e-4, iters=4000, warmup=0,
                    eval_every=200, eval_batches=50, dropout=0.1, cosine=False),
    "nanogpt": dict(n_layer=6, n_head=6, d_model=384, block_size=256,
                    batch_size=64, lr=1e-3, iters=5000, warmup=100,
                    eval_every=250, eval_batches=200, dropout=0.2, cosine=True),
}


def evaluate(model, val, cfg, device, gen):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(cfg["eval_batches"]):
            x, y = get_batch(val, cfg["block_size"], cfg["batch_size"], device, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                _, loss = model(x, y)
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def lr_at(it, cfg):
    if not cfg["cosine"]:
        return cfg["lr"]
    if it < cfg["warmup"]:
        return cfg["lr"] * (it + 1) / max(1, cfg["warmup"])
    prog = (it - cfg["warmup"]) / max(1, cfg["iters"] - cfg["warmup"])
    return cfg["lr"] * 0.1 + 0.5 * (cfg["lr"] - cfg["lr"] * 0.1) * (1 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(ARCHES), required=True)
    ap.add_argument("--mode", choices=["qk", "std", "rmsnorm_qk", "ika"], required=True)
    ap.add_argument("--p", type=float, default=2.0)  # ignored for rmsnorm_qk
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None, help="override for LR-stability sweep")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = dict(ARCHES[args.arch])
    if args.lr is not None:
        cfg["lr"] = args.lr
    p = float("inf") if args.p >= 1e6 else args.p

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, val, vocab = load_folds(args.data, args.k, args.fold)
    gen = torch.Generator().manual_seed(args.seed)

    model = GPT(vocab, cfg["block_size"], cfg["n_layer"], cfg["n_head"],
                cfg["d_model"], args.mode, p, cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            betas=(0.9, 0.95), weight_decay=0.1)

    t0 = time.time()
    val_hist, diverged = [], False
    for it in range(cfg["iters"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(it, cfg)
        x, y = get_batch(train, cfg["block_size"], cfg["batch_size"], device, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        if not torch.isfinite(loss):
            diverged = True; break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (it + 1) % cfg["eval_every"] == 0:
            vl = evaluate(model, val, cfg, device, gen)
            val_hist.append({"iter": it + 1, "val_loss": vl})

    best = min((h["val_loss"] for h in val_hist), default=float("nan"))
    probe_ok = (not diverged) and args.mode in ("qk", "std")
    ent = attention_entropy(model, val, cfg, device, gen) if probe_ok else float("nan")

    rec = dict(arch=args.arch, mode=args.mode, p=args.p, fold=args.fold,
               seed=args.seed, lr=cfg["lr"], best_val_loss=best,
               final_train_loss=float(loss.item()) if not diverged else float("nan"),
               attn_entropy=ent, diverged=diverged, wall_s=time.time() - t0,
               val_history=val_hist)
    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.arch}_{args.mode}_p{args.p}_f{args.fold}_s{args.seed}"
    if args.lr is not None:
        tag += f"_lr{args.lr:g}"
    with open(os.path.join(args.out, tag + ".json"), "w") as f:
        json.dump(rec, f, indent=2)
    print(f"[done] {tag}  best_val={best:.4f}  ent={ent:.3f}  "
          f"diverged={diverged}  {rec['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
