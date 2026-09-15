# Char-level GPT trainer for the focused attention study (char_level)

"""
Character-level GPT trainer on Tiny Shakespeare. One process trains one
(arch, mode, p, fold, seed) configuration and saves a JSON record:

  python -m src.training.train_char --arch nanogpt --mode qk --p 4 --fold 0 --seed 0 \
      --data tinyshakespeare.txt --out runs/

The experimental grid is defined in src/tools/enumerate_runs.py. All p values share
identical contiguous k-fold splits and seeds for paired evaluation. Runs execute
under bf16 autocast with deterministic seeding, and runs with non-finite loss are
marked as diverged. Records store validation loss history and diagnostic metrics
(attention entropy, logit gap, gradient norm before clipping). Learning rate
stability runs are flagged with lr_override. Reruns are cheap: a run whose
record already exists is skipped, and records are written with an atomic rename.
"""

import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.lp_attention import (build_attention, ATTN_IMPL_VERSION,
                                    ATTN_INIT_VERSION, IKA_IMPL_VERSION)


TRAIN_IMPL_VERSION = 1


def record_staleness(rec_path):
    """
    Reason string when a stored record must not be reused, else None

    Records written before the versioning existed carry no impl_version and are
    treated as current; known-bad records were archived manually when the
    RMSNorm gain was fixed. A record from an older implementation is archived
    instead of deleted, so its data is preserved but it never blocks a rerun.
    """
    try:
        with open(rec_path) as f:
            rec = json.load(f)
    except Exception as exc:
        return f"unreadable record ({exc})"

    version = rec.get("impl_version", ATTN_IMPL_VERSION)
    if version != ATTN_IMPL_VERSION:
        return f"impl_version={version}, expected {ATTN_IMPL_VERSION}"
    if rec.get("mode") in ("qk", "rmsnorm_qk") and rec.get("p") != 2:
        iv = rec.get("init_version", ATTN_INIT_VERSION)
        if iv != ATTN_INIT_VERSION:
            return f"init_version={iv}, expected {ATTN_INIT_VERSION}"
    if rec.get("mode") == "ika":
        kv = rec.get("ika_version", 1)
        if kv != IKA_IMPL_VERSION:
            return f"ika_version={kv}, expected {IKA_IMPL_VERSION}"
    if rec.get("train_impl_version") != TRAIN_IMPL_VERSION:
        return f"train_impl_version={rec.get('train_impl_version')}, expected {TRAIN_IMPL_VERSION}"
    return None


def archive_record(rec_path, out_dir):
    """Move a superseded record out of the analysis globs without deleting it"""
    archive = os.path.join(out_dir, "archive")
    os.makedirs(archive, exist_ok=True)
    base = os.path.basename(rec_path)[:-len(".json")]
    dest = os.path.join(archive, base + ".json")
    n = 1
    while os.path.exists(dest):
        dest = os.path.join(archive, f"{base}.{n}.json")
        n += 1
    os.replace(rec_path, dest)
    return dest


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
    """
    Pre-LN GPT with weight tying, parameterized by the attention kind

    kind and p configure every attention block through build_attention, and p
    may be float('inf') for the max metric
    """

    def __init__(self, vocab, block_size, n_layer, n_head, d_model,
                 kind, p, dropout):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_head, kind, p, dropout) for _ in range(n_layer)])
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


def load_folds(path, k, fold):
    """
    Contiguous k-fold split of the character stream: the fold `fold` is held
    out for validation, the remaining characters train
    """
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

    # Random contiguous windows, seeded through the shared generator
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + block_size]) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size]) for i in ix])
    return x.to(device), y.to(device)


# Measured attention metrics for analysis: entropy, logit gap and gradient norm
# are reported as functions of p on trained models
@torch.no_grad()
def attention_metrics(model, data, cfg, device, gen):
    """
    Mean attention entropy per query (nats), and the mean gap between the
    two largest attention logits, each averaged over heads and layers

    model: the trained GPT
    data: validation split the evaluation batch is drawn from
    cfg: the arch config dict with block_size
    gen: torch generator for the evaluation batch, the same one used in training

    Recomputes one batch eagerly, off the Flash path as a diagnostic metric, not as a training signal.
    """
    was_training = model.training
    model.eval()
    x, _ = get_batch(data, cfg["block_size"], 8, device, gen)
    ents, gaps = [], []
    h = model.drop(model.tok(x) + model.pos(torch.arange(x.size(1), device=device))[None])
    for blk in model.blocks:
        a = blk.attn
        z = blk.ln1(h)
        B, T, C = z.shape
        qkv = a.qkv(z).split(a.d_model, dim=2)
        q, k, _ = (t.view(B, T, a.n_head, a.d_k).transpose(1, 2) for t in qkv)

        # Rebuild the logits as how each family computes them
        fam = getattr(a, "family", getattr(a, "mode", "qk"))
        if fam == "qk":
            from src.model.lp_attention import lp_normalize
            q = lp_normalize(q, a.p) * a.alpha().view(1, a.n_head, 1, 1)
            k = lp_normalize(k, a.p)
            logits = q @ k.transpose(-1, -2)
        elif fam == "rmsnorm_qk":
            q = a._norm(q) * a.g_q * a.alpha().view(1, a.n_head, 1, 1)
            k = a._norm(k) * a.g_k
            logits = q @ k.transpose(-1, -2)
        else:
            logits = (q @ k.transpose(-1, -2)) * (a.d_k ** (-1.0 / a.p))

        mask = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))
        logits = logits.masked_fill(~mask, float("-inf"))
        att = torch.softmax(logits, dim=-1)
        ent = -(att * torch.log(att.clamp_min(1e-12))).sum(-1)  # dimension (B, H, T)
        ents.append(ent.mean().item())

        # Rows with one causal key have an undefined gap, dropped by isfinite
        top2 = torch.topk(logits, k=2, dim=-1).values           # dimension(B, H, T, 2)
        gap = top2[..., 0] - top2[..., 1]
        gap = gap[torch.isfinite(gap)]
        if gap.numel():
            gaps.append(gap.mean().item())
        h = blk(h)
    model.train(was_training)
    return float(np.mean(ents)), float(np.mean(gaps))


# Char-level architectures, matching the experiments of the manuscript
ARCHES = {
    "mingpt":  dict(n_layer=6, n_head=6, d_model=192, block_size=128,
                    batch_size=64, lr=3e-4, iters=4000, warmup=0,
                    eval_every=200, eval_batches=50, dropout=0.1, cosine=False),
    "nanogpt": dict(n_layer=6, n_head=6, d_model=384, block_size=256,
                    batch_size=64, lr=1e-3, iters=5000, warmup=100,
                    eval_every=250, eval_batches=200, dropout=0.2, cosine=True),
}


def evaluate(model, val, cfg, device, gen):
    """Mean validation loss over a fixed number of random batches"""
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
    ap.add_argument("--arch", choices=list(ARCHES), required=True, help="char-level architecture to train")
    ap.add_argument("--mode", choices=["qk", "std", "rmsnorm_qk", "ika"], required=True,
                    help="qk focused attention, std generalized scaling, "
                         "rmsnorm_qk and ika are the baselines")
    ap.add_argument("--p", type=float, default=2.0,
                    help="Lp exponent, 1e9 reads as the max metric, ignored for rmsnorm_qk")
    ap.add_argument("--fold", type=int, required=True, help="index of the fold held out for validation")
    ap.add_argument("--k", type=int, default=5, help="number of contiguous folds")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed for weights, batches and evaluation draws")
    ap.add_argument("--lr", type=float, default=None,
                    help="LR override for the stability sweep, absent in the main grid")
    ap.add_argument("--data", required=True, help="plain-text corpus, e.g. tinyshakespeare.txt")
    ap.add_argument("--out", required=True, help="directory for the run records")
    args = ap.parse_args()

    # The manifest encodes the max metric as 1e9
    cfg = dict(ARCHES[args.arch])
    if args.lr is not None:
        cfg["lr"] = args.lr
    p = float("inf") if args.p >= 1e6 else args.p
    tag = f"{args.arch}_{args.mode}_p{args.p}_f{args.fold}_s{args.seed}"
    if args.lr is not None:
        tag += f"_lr{args.lr:g}"

    # A record that exists means this run is already done, provided it comes
    # from the current attention implementation. Stale records are archived and
    # retrained, so fixing the code never leaves an invalid result in place.
    rec_path = os.path.join(args.out, tag + ".json")
    if os.path.exists(rec_path):
        reason = record_staleness(rec_path)
        if reason is None:
            print(f"[skip] {rec_path} already exists")
            return
        archived = archive_record(rec_path, args.out)
        print(f"[stale] archived {rec_path} ({reason}) to {archived}; retraining")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, val, vocab = load_folds(args.data, args.k, args.fold)
    gen = torch.Generator().manual_seed(args.seed)

    model = GPT(vocab, cfg["block_size"], cfg["n_layer"], cfg["n_head"],
                cfg["d_model"], args.mode, p, cfg["dropout"]).to(device)
    decay, nodecay = [], []
    for prm in model.parameters():
        if not prm.requires_grad:
            continue
        (decay if prm.dim() >= 2 else nodecay).append(prm)
    opt = torch.optim.AdamW(
        [dict(params=decay, weight_decay=0.1),
         dict(params=nodecay, weight_decay=0.0)],
        lr=cfg["lr"], betas=(0.9, 0.95), fused=(device == "cuda"))

    # The loss is checked before stepping, so a diverged run is flagged
    # instead of spreading NaNs throughout the record
    t0 = time.time()
    val_hist, diverged = [], False
    gn_sum, gn_n = 0.0, 0

    for it in range(cfg["iters"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(it, cfg)
        x, y = get_batch(train, cfg["block_size"], cfg["batch_size"], device, gen)
        
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)

        if not torch.isfinite(loss):
            # Flag the run as diverged and break out of the training loop
            diverged = True
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()

        # Gradient norm before clipping, averaged per eval interval. This is
        # the measured gradient evidence the theory section reports
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if math.isfinite(gn):
            gn_sum += gn
            gn_n += 1
        opt.step()

        if (it + 1) % cfg["eval_every"] == 0:
            vl = evaluate(model, val, cfg, device, gen)
            val_hist.append({"iter": it + 1, "val_loss": vl,
                             "grad_norm": gn_sum / gn_n if gn_n else float("nan")})
            gn_sum, gn_n = 0.0, 0

    best = min((h["val_loss"] for h in val_hist), default=float("nan"))

    # Eager attention metrics only cover the two fused families
    compute_metrics = (not diverged) and args.mode in ("qk", "std", "rmsnorm_qk")
    ent, gap = attention_metrics(model, val, cfg, device, gen) if compute_metrics \
        else (float("nan"), float("nan"))

    gns = [h.get("grad_norm", float("nan")) for h in val_hist]
    gn_mean = float(np.mean([g for g in gns if math.isfinite(g)])) \
        if any(math.isfinite(g) for g in gns) else float("nan")

    # One JSON record per run, with lr_override separating the stability
    # sweep from the main grid at analysis time
    rec = dict(arch=args.arch, mode=args.mode, p=args.p, fold=args.fold,
               seed=args.seed, lr=cfg["lr"], lr_override=args.lr is not None,
               impl_version=ATTN_IMPL_VERSION, init_version=ATTN_INIT_VERSION,
               ika_version=IKA_IMPL_VERSION,
               train_impl_version=TRAIN_IMPL_VERSION, best_val_loss=best,
               final_train_loss=float(loss.item()) if not diverged else float("nan"),
               attn_entropy=ent, attn_logit_gap=gap, grad_norm_mean=gn_mean,
               diverged=diverged, wall_s=time.time() - t0,
               val_history=val_hist)
    
    os.makedirs(args.out, exist_ok=True)

    # Atomic write: the rename lands the full record or nothing, so the skip
    # check never sees a half-written file
    tmp = rec_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=2)
    os.replace(tmp, rec_path)
    print(f"[done] {tag}  best_val={best:.4f}  ent={ent:.3f}  gap={gap:.3f}  "
          f"diverged={diverged}  {rec['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
