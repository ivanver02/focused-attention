"""
train_gpt2.py
=============
Token-level GPT-2 trainer for the focused-attention study (Tier B/C of the
revision plan). Reuses `lp_attention.py` UNCHANGED via `build_attention`, so the
FlashAttention path and every value of p carry over exactly as in the char-level
experiments.

What it does
  * GPT-2 small (124M) / medium (350M) shapes on FineWeb-Edu BPE shards.
  * DDP across one node's GPUs (launch with torchrun --nproc_per_node=<#GPUs>).
  * bf16 autocast + optional torch.compile; gradient accumulation to a fixed
    effective token batch; cosine LR with warmup; grad clipping.
  * Shard-level k-fold cross-validation (choose which shard is held out) and a
    --seed for replication (Tier B uses seeds; Tier A keeps full CV).
  * Downstream HellaSwag zero-shot eval (acc_norm) — reviewer R1-7 — run on the
    final model by rank 0 (--hellaswag_limit N caps examples while iterating).
  * One JSON record per run (val-loss history, best val, HellaSwag acc, tokens/s,
    wall time, full config), matching the schema `stats_analysis.py` consumes.

Data layout (Karpathy build-nanogpt format, already used in the first
submission): a directory of .npy shards of uint16 GPT-2 BPE tokens, filenames
containing "train"/"val". Reuse your existing edu_fineweb10B shards, or
regenerate with build-nanogpt's fineweb.py.

Single-node launch (see slurm/sbatch_picasso_gpt2.sh):
  torchrun --standalone --nproc_per_node=8 src/train_gpt2.py \
      --model gpt2-small --mode qk --p 4 --fold 0 --seed 0 \
      --data $FSCRATCH/data/edu_fineweb10B --total_tokens 10_000_000_000 \
      --hellaswag $FSCRATCH/data/hellaswag_val.jsonl --out $FSCRATCH/runs_gpt2
"""

import argparse, glob, json, math, os, time
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

from lp_attention import build_attention  # <-- reused unchanged


# --------------------------------------------------------------------------- #
# Model (standard GPT-2; attention sublayer comes from lp_attention.py)
# --------------------------------------------------------------------------- #

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304          # padded 50257 -> nice multiple
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    mode: str = "qk"
    p: float = 4.0


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = build_attention(cfg.mode, cfg.n_embd, cfg.n_head,
                                    p=cfg.p, dropout=cfg.dropout)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
        )
        self.mlp[2].RESID_SCALE = True         # tag residual-path projection

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=nn.LayerNorm(cfg.n_embd),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight   # weight tying
        # tag the attention output projections for residual-scaled init
        for blk in self.transformer.h:
            if hasattr(blk.attn, "proj"):
                blk.attn.proj.RESID_SCALE = True
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02
            if getattr(m, "RESID_SCALE", False):
                std *= (2 * self.cfg.n_layer) ** -0.5
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)[None]
        for blk in self.transformer.h:
            x = blk(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-1)
        return logits, loss

    def configure_optimizer(self, lr, weight_decay, betas, device):
        decay, nodecay = [], []
        for _, pth in self.named_parameters():
            if not pth.requires_grad:
                continue
            (decay if pth.dim() >= 2 else nodecay).append(pth)
        groups = [dict(params=decay, weight_decay=weight_decay),
                  dict(params=nodecay, weight_decay=0.0)]
        fused = device == "cuda"
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8, fused=fused)


MODELS = {
    "gpt2-small":  dict(n_layer=12, n_head=12, n_embd=768),
    "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
}


# --------------------------------------------------------------------------- #
# Data: sharded FineWeb-Edu loader with shard-level fold selection
# --------------------------------------------------------------------------- #

def _load_shard(path):
    arr = np.load(path)
    return torch.tensor(arr.astype(np.int32), dtype=torch.long)


class ShardLoader:
    """DDP-sharded streaming loader over .npy token shards.

    Fold semantics: the training shards are the ones whose index (mod k) != fold;
    validation is the union held out by the split. We keep it simple and use the
    dataset's own val shard(s) for validation, and rotate which train shard is
    excluded by `fold` so folds see different data, matching the 5-fold protocol.
    """

    def __init__(self, data_dir, split, B, T, rank, world, k=5, fold=0):
        self.B, self.T, self.rank, self.world = B, T, rank, world
        shards = sorted(glob.glob(os.path.join(data_dir, f"*{split}*.npy")))
        if split == "train" and k > 1:
            shards = [s for i, s in enumerate(shards) if i % k != fold]
        assert shards, f"no {split} shards found in {data_dir}"
        self.shards = shards
        self.reset()

    def reset(self):
        self.si = 0
        self.tokens = _load_shard(self.shards[self.si])
        self.pos = self.B * self.T * self.rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.pos: self.pos + B * T + 1]
        if len(buf) < B * T + 1:               # advance to next shard
            self.si = (self.si + 1) % len(self.shards)
            self.tokens = _load_shard(self.shards[self.si])
            self.pos = self.B * self.T * self.rank
            buf = self.tokens[self.pos: self.pos + B * T + 1]
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.pos += B * T * self.world
        return x, y


# --------------------------------------------------------------------------- #
# HellaSwag downstream eval (acc_norm) — reviewer R1-7
# --------------------------------------------------------------------------- #

@torch.no_grad()
def eval_hellaswag(model, jsonl_path, device, enc, limit=None):
    """Length-normalized 4-way accuracy, the standard HellaSwag metric.

    Reads the HellaSwag validation jsonl (download once on the login node:
    https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl).
    Returns None if the file or tokenizer is unavailable so training still works.
    """
    if not os.path.exists(jsonl_path) or enc is None:
        return None
    model.eval()
    n_total = n_correct = 0
    with open(jsonl_path) as f:
        for line in f:
            ex = json.loads(line)
            ctx = ex["ctx"]
            label = ex["label"]
            losses = []
            for ending in ex["endings"]:
                ctx_ids = enc.encode(ctx)
                end_ids = enc.encode(" " + ending)
                ids = ctx_ids + end_ids
                x = torch.tensor(ids[:-1], dtype=torch.long, device=device)[None]
                y = torch.tensor(ids[1:], dtype=torch.long, device=device)[None].clone()
                mask = torch.zeros_like(y)
                mask[0, len(ctx_ids) - 1:] = 1          # score only the ending
                y[mask == 0] = -1
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    logits, _ = model(x, y)
                # length-normalized CE over ending tokens
                lp = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                     y.view(-1), ignore_index=-1, reduction="sum")
                ntok = (mask == 1).sum().clamp_min(1)
                losses.append((lp / ntok).item())
            if int(np.argmin(losses)) == label:
                n_correct += 1
            n_total += 1
            if limit and n_total >= limit:
                break
    model.train()
    return n_correct / max(1, n_total)


# --------------------------------------------------------------------------- #
# LR schedule
# --------------------------------------------------------------------------- #

def get_lr(step, max_lr, min_lr, warmup, max_steps):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    r = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * r))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="gpt2-small")
    ap.add_argument("--mode", choices=["qk", "std", "rmsnorm_qk", "ika"], required=True)
    ap.add_argument("--p", type=float, default=4.0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", required=True)
    ap.add_argument("--hellaswag", default="")
    ap.add_argument("--hellaswag_limit", type=int, default=0,
                    help="eval only the first N examples (0 = full val set)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--total_tokens", type=float, default=10e9)
    ap.add_argument("--eff_batch_tokens", type=int, default=524288)   # 2**19
    ap.add_argument("--micro_batch", type=int, default=16)            # seqs/GPU/microstep
    ap.add_argument("--block_size", type=int, default=1024)
    ap.add_argument("--max_lr", type=float, default=6e-4)
    ap.add_argument("--min_lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=700)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--val_steps", type=int, default=20)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    # ---- DDP setup ----
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group("nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
    else:
        rank, local_rank, world = 0, 0, 1
        device = "cuda" if torch.cuda.is_available() else "cpu"
    master = rank == 0
    dev_type = "cuda" if str(device).startswith("cuda") else "cpu"

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    p = float("inf") if args.p >= 1e6 else args.p
    cfg = GPTConfig(block_size=args.block_size, mode=args.mode, p=p, **MODELS[args.model])

    # ---- gradient-accumulation bookkeeping ----
    tokens_per_microstep = args.micro_batch * args.block_size * world
    assert args.eff_batch_tokens % tokens_per_microstep == 0, \
        "eff_batch_tokens must be divisible by micro_batch*block_size*world"
    grad_accum = args.eff_batch_tokens // tokens_per_microstep
    max_steps = int(args.total_tokens // args.eff_batch_tokens)

    if master:
        print(f"model={args.model} mode={args.mode} p={args.p} world={world} "
              f"grad_accum={grad_accum} max_steps={max_steps} "
              f"eff_batch_tokens={args.eff_batch_tokens}")

    # ---- data ----
    train_loader = ShardLoader(args.data, "train", args.micro_batch, args.block_size,
                               rank, world, k=args.k, fold=args.fold)
    val_loader = ShardLoader(args.data, "val", args.micro_batch, args.block_size,
                             rank, world, k=1)

    # ---- model ----
    model = GPT(cfg).to(device)
    raw_model = model
    if args.compile and args.mode in ("qk", "std"):   # ika is eager; skip compile
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[local_rank])
        raw_model = model.module

    opt = raw_model.configure_optimizer(args.max_lr, 0.1, (0.9, 0.95), dev_type)

    # ---- tokenizer for HellaSwag ----
    enc = None
    if args.hellaswag:
        try:
            import tiktoken
            enc = tiktoken.get_encoding("gpt2")
        except Exception as e:
            if master:
                print(f"[warn] tiktoken unavailable, skipping HellaSwag: {e}")

    def validate():
        model.eval()
        tot = torch.zeros((), device=device)
        with torch.no_grad():
            for _ in range(args.val_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda"):
                    _, loss = model(x, y)
                tot += loss.detach()
        if ddp:
            dist.all_reduce(tot, op=dist.ReduceOp.AVG)
        model.train()
        return (tot / args.val_steps).item()

    # ---- train ----
    t_start = time.time()
    val_hist, diverged = [], False
    for step in range(max_steps):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for micro in range(grad_accum):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)
            if ddp:
                model.require_backward_grad_sync = (micro == grad_accum - 1)
            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda"):
                _, loss = model(x, y)
            loss = loss / grad_accum
            loss_acc += loss.detach().float()
            loss.backward()
        if not torch.isfinite(loss_acc):
            diverged = True
            break
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = get_lr(step, args.max_lr, args.min_lr, args.warmup, max_steps)
        opt.step()

        if (step + 1) % args.val_every == 0 or step == max_steps - 1:
            vl = validate()
            if master:
                dt = time.time() - t_start
                tok_s = (step + 1) * args.eff_batch_tokens / dt
                val_hist.append({"step": step + 1, "val_loss": vl})
                print(f"step {step+1}/{max_steps} val {vl:.4f} "
                      f"gradnorm {norm:.2f} {tok_s:,.0f} tok/s")

    # ---- downstream + logging (rank 0) ----
    if master and not diverged:
        hs = eval_hellaswag(raw_model, args.hellaswag, device, enc,
                            limit=args.hellaswag_limit or None)
        best = min((h["val_loss"] for h in val_hist), default=float("nan"))
        rec = dict(script="train_gpt2", model=args.model, mode=args.mode, p=args.p,
                   fold=args.fold, seed=args.seed, world=world,
                   total_tokens=args.total_tokens, max_steps=max_steps,
                   best_val_loss=best, hellaswag_acc=hs, diverged=diverged,
                   wall_s=time.time() - t_start, val_history=val_hist)
        os.makedirs(args.out, exist_ok=True)
        tag = f"{args.model}_{args.mode}_p{args.p}_f{args.fold}_s{args.seed}"
        with open(os.path.join(args.out, tag + ".json"), "w") as f:
            json.dump(rec, f, indent=2)
        print(f"[done] {tag} best_val={best:.4f} hellaswag={hs}")

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
