# Token-level GPT-2 trainer for the focused attention study (gpt2_small / gpt2_medium)

"""
GPT-2 small (124M) and medium (350M) on FineWeb-Edu BPE shards, DDP over
one node via torchrun, bf16 autocast with optional torch.compile, gradient
accumulation to a fixed effective token batch, cosine LR with warmup and grad
clipping. The attention comes from lp_attention.py unchanged, so the Flash
path and every value of p carry over from the char-level runs. The gpt2_small runs
use seeds while char_level keeps the full cross-validation. The final model runs
the HellaSwag and LAMBADA zero-shot evals on rank 0, and each run writes one
JSON record in the schema stats_analysis.py already consumes. Reruns are
cheap: a run whose record already exists is skipped on every rank, and
records are written with an atomic rename. Long runs are also checkpointed
every --ckpt_secs seconds, so a job killed by the Slurm walltime resumes from
the last save instead of restarting.

Data: a directory of .npy shards of uint16 GPT-2 BPE tokens, filenames
containing "train"/"val" (Karpathy build-nanogpt format). Pre-tokenized
edu_fineweb10B shards can be used directly or generated with prepare_fineweb.py.

  torchrun --standalone --nproc_per_node=8 -m src.training.train_gpt2 \
      --model gpt2-small --mode qk --p 4 --fold 0 --seed 0 \
      --data $FSCRATCH/data/edu_fineweb10B --total_tokens 10_000_000_000 \
      --hellaswag $FSCRATCH/data/hellaswag_val.jsonl --out $FSCRATCH/runs_gpt2

Submit through slurm/sbatch_picasso_gpt2.sh.
"""

import argparse, glob, json, math, os, time
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

from src.model.lp_attention import (build_attention, lp_normalize, ATTN_IMPL_VERSION,
                                    ATTN_INIT_VERSION, IKA_IMPL_VERSION)


# bf16 autocast is on by default; --fp32 turns it off (and disables TF32) for the
# full-precision ablation. Kept as a module flag so the eval helpers, which do not
# receive args, follow the same setting.
AUTOCAST = True


def record_staleness(rec_path):
    """
    Reason string when a stored record must not be reused, else None

    A record without impl_version is taken as current. A record from an older
    implementation is archived instead of deleted, so it never blocks a rerun.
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


CKPT_VERSION = 1
CKPT_MARGIN = 180


def _slurm_deadline(margin=CKPT_MARGIN):
    end = os.environ.get("SLURM_JOB_END_TIME")
    if end and end.isdigit() and int(end) > 0:
        return int(end) - margin
    start, limit = os.environ.get("SLURM_JOB_START_TIME"), os.environ.get("SLURM_JOB_TIME_LIMIT")
    try:
        if int(start) > 0 and int(limit) > 0:
            return int(start) + int(limit) - margin
    except (TypeError, ValueError):
        pass
    return None


def _ckpt_path(out_dir, tag):
    return os.path.join(out_dir, tag + ".ckpt")


def save_checkpoint(path, payload):
    """Atomic torch.save so a crash never leaves a half-written checkpoint"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path):
    """weights_only=False is needed for the numpy RNG state in the payload"""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[warn] unreadable checkpoint {path}: {exc}")
        return None


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # padded from 50257 so it is a nice multiple for the embedding table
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
        self.mlp[2].RESID_SCALE = True   # projection on the residual path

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

        # Tag the attention output projections too, so the scaled init below covers them
        for blk in self.transformer.h:
            if hasattr(blk.attn, "proj"):
                blk.attn.proj.RESID_SCALE = True
        self.apply(self._init_weights)

    def _init_weights(self, m):
        # GPT-2 init scaled for the residual branches: their output projections get a 1/sqrt(2L) std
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

    @torch.no_grad()
    def attention_metrics(self, idx):
        """
        Mean attention entropy (nats) and mean top-1 minus top-2 logit gap,
        averaged over heads and layers, from one eager forward pass

        This is the token-level counterpart of the char probe in train_char.py
        and covers the fused families (qk, std) plus the Lp-generalized
        RMSNorm-QK; ika returns NaN. It recomputes the logits off the Flash
        path, as a diagnostic, not as a training signal, so it never affects
        optimization.
        """
        was_training = self.training
        self.eval()
        T = idx.size(1)
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)[None]
        mask = torch.tril(torch.ones(T, T, device=idx.device, dtype=torch.bool))
        ents, gaps = [], []

        for blk in self.transformer.h:
            a = blk.attn
            if getattr(a, "family", None) not in ("qk", "std", "rmsnorm_qk"):
                x = blk(x)
                continue

            logits = self.block_logits(a, blk.ln_1(x))
            logits = logits.masked_fill(~mask, float("-inf"))
            att = torch.softmax(logits, dim=-1)
            ent = -(att * torch.log(att.clamp_min(1e-12))).sum(-1)
            ents.append(ent.mean().item())

            top2 = torch.topk(logits, k=2, dim=-1).values
            gap = top2[..., 0] - top2[..., 1]
            gap = gap[torch.isfinite(gap)]
            if gap.numel():
                gaps.append(gap.mean().item())

            x = blk(x)

        self.train(was_training)
        return (float(np.mean(ents)) if ents else float("nan"),
                float(np.mean(gaps)) if gaps else float("nan"))

    @staticmethod
    def block_logits(a, z):
        """
        Attention logits of one block as its family computes them, rebuilt off
        the Flash path from the normalized block input z
        """
        B, T, C = z.shape
        q, k, _ = a.qkv(z).split(C, dim=2)
        q = q.view(B, T, a.n_head, a.d_k).transpose(1, 2)
        k = k.view(B, T, a.n_head, a.d_k).transpose(1, 2)

        if a.family == "qk":
            q = lp_normalize(q, a.p) * a.alpha().view(1, a.n_head, 1, 1)
            k = lp_normalize(k, a.p)
            return q @ k.transpose(-1, -2)
        if a.family == "rmsnorm_qk":
            q = a._norm(q) * a.g_q * a.alpha().view(1, a.n_head, 1, 1)
            k = a._norm(k) * a.g_k
            return q @ k.transpose(-1, -2)
        return (q @ k.transpose(-1, -2)) * a._std_scale

    @torch.no_grad()
    def logit_probe(self, idx):
        """
        Largest absolute attention logit of each layer on a fixed batch, for
        the logit-growth curves along training

        For query-key normalization it also returns the largest gain of each
        layer and the bound it sets on the logits, alpha * max(1, d_k^(1-2/p)),
        so the curves can be read against the bound of the theory section.
        Like attention_metrics it runs eager and never touches optimization.
        """
        was_training = self.training
        self.eval()
        T = idx.size(1)
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)[None]
        mask = torch.tril(torch.ones(T, T, device=idx.device, dtype=torch.bool))
        max_logit, max_alpha, logit_bound = [], [], []

        for blk in self.transformer.h:
            a = blk.attn
            if getattr(a, "family", None) not in ("qk", "std", "rmsnorm_qk"):
                x = blk(x)
                continue

            # Masked entries are set to zero, so they never win the maximum
            logits = self.block_logits(a, blk.ln_1(x)).float()
            max_logit.append(logits.masked_fill(~mask, 0.0).abs().amax().item())

            # Only the single-gain family has the bound of the theory section
            if a.family == "qk":
                alpha = a.alpha().max().item()
                max_alpha.append(alpha)
                logit_bound.append(alpha * max(1.0, a.d_k ** (1.0 - 2.0 / a.p)))

            x = blk(x)

        self.train(was_training)
        return dict(max_logit=max_logit, max_alpha=max_alpha, logit_bound=logit_bound)

    def configure_optimizer(self, lr, weight_decay, betas, device):
        """
        AdamW with decay on matrices only

        device is the device type string, and "cuda" selects the fused
        implementation
        """
        # Decay for matrices, no decay for biases and one-dimensional params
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


def _load_shard(path):
    arr = np.load(path)
    return torch.tensor(arr.astype(np.int32), dtype=torch.long)


class ShardLoader:
    """
    DDP-sharded streaming loader over .npy token shards

    B and T are the micro-batch and sequence length, rank and world the DDP
    rank and world size. Validation reads the dataset's own val shards. For
    training with k > 1, the loader excludes one in every k train shards
    according to `fold`, so folds see different data and the 5-fold protocol
    carries over to the token level.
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

    def state_dict(self):
        """Only the shard index and the offset inside it are needed to resume"""
        return {"si": self.si, "pos": self.pos}

    def load_state_dict(self, sd):
        self.si = sd["si"]
        self.tokens = _load_shard(self.shards[self.si])
        self.pos = sd["pos"]

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.pos: self.pos + B * T + 1]

        if len(buf) < B * T + 1: # advance to next shard
            self.si = (self.si + 1) % len(self.shards)
            self.tokens = _load_shard(self.shards[self.si])
            self.pos = self.B * self.T * self.rank
            buf = self.tokens[self.pos: self.pos + B * T + 1]

        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.pos += B * T * self.world
        return x, y


@torch.no_grad()
def eval_hellaswag(model, jsonl_path, device, enc, limit=None):
    """
    Length-normalized 4-way accuracy, the standard HellaSwag metric

    enc is the GPT-2 BPE encoder from tiktoken, limit caps the examples for
    quick iterations. Reads the HellaSwag validation jsonl, downloaded beforehand from
    https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl

    Returns None when the file or the tokenizer is unavailable, and training
    still finishes without the eval.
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

                block = model.cfg.block_size
                if len(ids) > block:
                    crop = len(ids) - block
                    ids = ids[crop:]
                    start = max(0, len(ctx_ids) - crop)
                else:
                    start = len(ctx_ids)

                x = torch.tensor(ids[:-1], dtype=torch.long, device=device)[None]
                y = torch.tensor(ids[1:], dtype=torch.long, device=device)[None].clone()

                # Score only the ending tokens, with -1 marking positions to ignore
                mask = torch.zeros_like(y)
                mask[0, max(0, start - 1):] = 1
                y[mask == 0] = -1
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=device.startswith("cuda") and AUTOCAST):
                    logits, _ = model(x, y)
                # Length-normalized CE over the ending tokens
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


@torch.no_grad()
def eval_lambada(model, jsonl_path, device, enc, limit=None):
    """
    LAMBADA (openai) accuracy on the next word, downstream eval #2

    enc is the GPT-2 BPE encoder from tiktoken, limit caps the examples for
    quick iterations. llm.c-style protocol: encode the sentence and predict
    its last token from the prefix. Accepts jsonl lines with a "text" field
    (HF lambada_openai) or "context"/"target" pairs. 
    
    Returns None when the file or tokenizer is unavailable.
    """
    if not os.path.exists(jsonl_path) or enc is None:
        return None
    model.eval()
    n_total = n_correct = 0

    with open(jsonl_path) as f:
        for line in f:
            ex = json.loads(line)

            # With a "text" field the target is the last token of the sentence
            block = model.cfg.block_size
            if "text" in ex:
                ids = enc.encode(ex["text"])[-block:]
                x, tgt = ids[:-1], ids[-1]
            else:
                ids = enc.encode(ex["context"])
                x = ids[-block:]
                tgt = enc.encode(" " + ex["target"])[0]

            if len(x) < 2:
                continue
            xt = torch.tensor(x, dtype=torch.long, device=device)[None]

            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device.startswith("cuda") and AUTOCAST):
                logits, _ = model(xt)
            n_correct += int(logits[0, -1].argmax().item() == tgt)
            n_total += 1
            if limit and n_total >= limit:
                break

    model.train()
    return n_correct / max(1, n_total)


def get_lr(step, max_lr, min_lr, warmup, max_steps):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    r = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * r))


def main():
    # Model and attention configuration
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="gpt2-small",
                    help="GPT-2 shape, small 124M or medium 350M")
    ap.add_argument("--mode", choices=["qk", "std", "rmsnorm_qk", "ika"], required=True,
                    help="qk focused attention, std generalized scaling, "
                         "rmsnorm_qk and ika are the baselines")
    ap.add_argument("--p", type=float, default=4.0,
                    help="Lp exponent, 1e9 reads as the max metric")
    ap.add_argument("--fold", type=int, default=0,
                    help="shard-level fold, one in every k training shards is excluded")
    ap.add_argument("--k", type=int, default=5, help="number of shard-level folds")
    ap.add_argument("--seed", type=int, default=0, help="seed for weights and data order")
    ap.add_argument("--data", required=True,
                    help="directory of FineWeb-Edu .npy token shards")
    ap.add_argument("--out", required=True, help="directory for the run records")
    ap.add_argument("--ckpt_dir", default="",
                    help="directory for checkpoints, default <out>/checkpoints")

    # Data budget
    ap.add_argument("--total_tokens", type=float, default=10e9,
                    help="training budget in tokens, 10e9 reproduces the GPT-2 recipe")
    ap.add_argument("--eff_batch_tokens", type=int, default=524288,
                    help="tokens per optimizer step after accumulation, 2**19")
    ap.add_argument("--micro_batch", type=int, default=16,
                    help="sequences per GPU per microstep, lower it on OOM")
    ap.add_argument("--block_size", type=int, default=1024,
                    help="sequence length")

    # Optimization schedule
    ap.add_argument("--max_lr", type=float, default=6e-4, help="peak LR reached after warmup")
    ap.add_argument("--min_lr", type=float, default=6e-5, help="final cosine LR")
    ap.add_argument("--warmup", type=int, default=700, help="linear warmup steps")
    ap.add_argument("--val_every", type=int, default=250,
                    help="steps between validations")
    ap.add_argument("--val_steps", type=int, default=20,
                    help="validation batches averaged per check")
    ap.add_argument("--ckpt_secs", type=int, default=900,
                    help="seconds between mid-run checkpoints; <=0 disables them")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the fused families, ika stays eager")
    ap.add_argument("--fp32", action="store_true",
                    help="disable bf16 autocast and TF32 (full-precision ablation)")
    ap.add_argument("--stop_step", type=int, default=0,
                    help="stop at this step without changing the schedule of the full "
                         "budget, 0 trains the whole budget")
    ap.add_argument("--probe_logits", action="store_true",
                    help="record the largest attention logit of each layer at every "
                         "validation, and the gain and logit bound of the qk family")

    # Downstream evals, where a limit of 0 runs the full set
    ap.add_argument("--hellaswag", default="",
                    help="path to hellaswag_val.jsonl, empty skips the eval")
    ap.add_argument("--hellaswag_limit", type=int, default=0,
                    help="cap on HellaSwag examples while iterating")
    ap.add_argument("--lambada", default="",
                    help="path to lambada_openai_val.jsonl, empty skips the eval")
    ap.add_argument("--lambada_limit", type=int, default=0,
                    help="cap on LAMBADA examples while iterating")
    args = ap.parse_args()
    tag = f"{args.model}_{args.mode}_p{args.p}_f{args.fold}_s{args.seed}"

    # An existing record from the current implementation means the run is done.
    # All ranks read the same record and decide together, and rank 0 archives an
    # older one before the run is trained again
    rec_path = os.path.join(args.out, tag + ".json")
    rank_env = int(os.environ.get("RANK", "0"))
    if os.path.exists(rec_path):
        reason = record_staleness(rec_path)
        if reason is None:
            if rank_env == 0:
                print(f"[skip] {rec_path} already exists")
            return
        if rank_env == 0:
            archived = archive_record(rec_path, args.out)
            print(f"[stale] archived {rec_path} ({reason}) to {archived}; retraining")

    # DDP: one process per GPU, device follows the local rank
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

    global AUTOCAST
    AUTOCAST = not args.fp32
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = not args.fp32
    torch.backends.cudnn.allow_tf32 = not args.fp32

    # The manifest encodes the max metric as 1e9
    p = float("inf") if args.p >= 1e6 else args.p
    cfg = GPTConfig(block_size=args.block_size, mode=args.mode, p=p, **MODELS[args.model])

    # Gradient accumulation to a fixed effective token batch
    tokens_per_microstep = args.micro_batch * args.block_size * world
    assert args.eff_batch_tokens % tokens_per_microstep == 0, \
        "eff_batch_tokens must be divisible by micro_batch*block_size*world"
    grad_accum = args.eff_batch_tokens // tokens_per_microstep
    max_steps = int(args.total_tokens // args.eff_batch_tokens)

    # The learning rate still follows the full budget, the run just ends earlier
    last_step = min(max_steps, args.stop_step) if args.stop_step > 0 else max_steps

    if master:
        print(f"model={args.model} mode={args.mode} p={args.p} world={world} "
              f"grad_accum={grad_accum} max_steps={max_steps} "
              f"eff_batch_tokens={args.eff_batch_tokens}")

    train_loader = ShardLoader(args.data, "train", args.micro_batch, args.block_size,
                               rank, world, k=args.k, fold=args.fold)
    val_loader = ShardLoader(args.data, "val", args.micro_batch, args.block_size,
                             rank, world, k=1)

    # The probe uses one fixed validation batch from its own loader, so the
    # validation of the run does not change
    probe_x = None
    if args.probe_logits and master:
        probe_x, _ = ShardLoader(args.data, "val", 2, args.block_size, 0, 1, k=1).next_batch()
        probe_x = probe_x.to(device)

    model = GPT(cfg).to(device)
    raw_model = model
    state_model = model

    if args.compile and args.mode in ("qk", "std", "rmsnorm_qk"):   # ika runs eager, no compile
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[local_rank])
        raw_model = model.module

    opt = raw_model.configure_optimizer(args.max_lr, 0.1, (0.9, 0.95), dev_type)

    # Tokenizer for the downstream evals, loaded only when one is requested
    enc = None
    if args.hellaswag or args.lambada:
        try:
            import tiktoken
            enc = tiktoken.get_encoding("gpt2")
        except Exception as e:
            if master:
                print(f"[warn] tiktoken unavailable, skipping downstream evals: {e}")

    def validate():
        model.eval()
        tot = torch.zeros((), device=device)

        with torch.no_grad():
            for _ in range(args.val_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda" and AUTOCAST):
                    _, loss = model(x, y)
                tot += loss.detach()

        if ddp:
            dist.all_reduce(tot, op=dist.ReduceOp.AVG)
        model.train()
        return (tot / args.val_steps).item()

    ckpt_dir = args.ckpt_dir or os.path.join(args.out, "checkpoints")
    ckpt_path = _ckpt_path(ckpt_dir, tag)
    use_ckpt = args.ckpt_secs > 0
    resume_path = lambda r: os.path.join(ckpt_dir, f"{tag}.resume.r{r}")
    deadline = _slurm_deadline() if use_ckpt else None
    ckpt_cfg = dict(model=args.model, mode=args.mode, p=args.p, fold=args.fold,
                    seed=args.seed, k=args.k, block_size=args.block_size,
                    micro_batch=args.micro_batch,
                    eff_batch_tokens=args.eff_batch_tokens,
                    total_tokens=args.total_tokens,
                    max_lr=args.max_lr, min_lr=args.min_lr, warmup=args.warmup,
                    val_every=args.val_every, val_steps=args.val_steps, world=world)
    start_step, elapsed_prev = 0, 0.0
    val_hist, diverged, stopped_early = [], False, False
    gn_sum, gn_n = 0.0, 0

    # Gradient norm between two validations, so the record keeps its curve
    gn_win_sum, gn_win_n, gn_win_max = 0.0, 0, 0.0

    def bcast(value):
        if not ddp:
            return value
        flag = torch.tensor([1 if value else 0], device=device)
        dist.broadcast(flag, src=0)
        return bool(flag.item())

    def save_all(step):
        if master:
            save_checkpoint(ckpt_path, dict(
                ckpt_version=CKPT_VERSION, impl_version=ATTN_IMPL_VERSION,
                config=ckpt_cfg, data_dir=args.data, step=step,
                model=state_model.state_dict(), optimizer=opt.state_dict(),
                val_hist=val_hist, gn_sum=gn_sum, gn_n=gn_n,
                gn_win=(gn_win_sum, gn_win_n, gn_win_max),
                elapsed_s=time.time() - t_start))
        save_checkpoint(resume_path(rank), dict(
            ckpt_version=CKPT_VERSION, impl_version=ATTN_IMPL_VERSION,
            config=ckpt_cfg, data_dir=args.data, step=step,
            train_loader=train_loader.state_dict(),
            val_loader=val_loader.state_dict(),
            rng_torch=torch.get_rng_state(), rng_numpy=np.random.get_state(),
            rng_cuda=torch.cuda.get_rng_state_all() if dev_type == "cuda" else None))

    ok_resume = False
    if use_ckpt and os.path.exists(ckpt_path) and master:
        ck = load_checkpoint(ckpt_path)
        ok_resume = bool(
            ck and ck.get("ckpt_version") == CKPT_VERSION
            and ck.get("impl_version") == ATTN_IMPL_VERSION
            and ck.get("config") == ckpt_cfg
            and ck.get("data_dir") == args.data
            and all(os.path.exists(resume_path(r)) for r in range(world)))
        if ck and not ok_resume:
            print(f"[warn] ignoring incompatible checkpoint {ckpt_path}")
    ok_resume = bcast(ok_resume)
    if ok_resume:
        ck = load_checkpoint(ckpt_path)
        rs = load_checkpoint(resume_path(rank))
        state_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        train_loader.load_state_dict(rs["train_loader"])
        val_loader.load_state_dict(rs["val_loader"])
        start_step = ck["step"]
        val_hist = ck["val_hist"]
        gn_sum, gn_n = ck["gn_sum"], ck["gn_n"]
        gn_win_sum, gn_win_n, gn_win_max = ck.get("gn_win", (0.0, 0, 0.0))
        elapsed_prev = ck.get("elapsed_s", 0.0)
        torch.set_rng_state(rs["rng_torch"])
        np.random.set_state(rs["rng_numpy"])
        if dev_type == "cuda" and rs.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(rs["rng_cuda"])
        if master:
            print(f"[resume] {tag} from step {start_step}/{max_steps} "
                  f"(elapsed {elapsed_prev:.0f}s)")

    t_start = time.time() - elapsed_prev
    last_ckpt = time.time()
    for step in range(start_step, last_step):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0

        # Gradient sync only on the last microstep of each accumulation
        for micro in range(grad_accum):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)
            if ddp:
                model.require_backward_grad_sync = (micro == grad_accum - 1)

            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda" and AUTOCAST):
                _, loss = model(x, y)
            loss = loss / grad_accum
            loss_acc += loss.detach().float()
            loss.backward()

        # Same divergence check as the char-level trainer
        if not torch.isfinite(loss_acc):
            diverged = True
            break
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(norm):
            gn_sum += float(norm)
            gn_n += 1
            gn_win_sum += float(norm)
            gn_win_n += 1
            gn_win_max = max(gn_win_max, float(norm))

        for g in opt.param_groups:
            g["lr"] = get_lr(step, args.max_lr, args.min_lr, args.warmup, max_steps)
        opt.step()

        if (step + 1) % args.val_every == 0 or step == last_step - 1:
            vl = validate()
            if master:
                dt = time.time() - t_start
                tok_s = (step + 1) * args.eff_batch_tokens / dt
                entry = {"step": step + 1, "val_loss": vl,
                         "grad_norm": gn_win_sum / gn_win_n if gn_win_n else float("nan"),
                         "grad_norm_max": gn_win_max}

                # Probe in full precision, outside autocast, to compare with the bound
                if probe_x is not None:
                    entry.update(raw_model.logit_probe(probe_x))

                val_hist.append(entry)
                print(f"step {step+1}/{max_steps} val {vl:.4f} "
                      f"gradnorm {norm:.2f} {tok_s:,.0f} tok/s")
            gn_win_sum, gn_win_n, gn_win_max = 0.0, 0, 0.0

        if use_ckpt:
            stop = bcast(time.time() >= deadline) if deadline is not None else False
            if stop and (step + 1) < last_step:
                stopped_early = True
                save_all(step + 1)
                if master:
                    print(f"[walltime] {tag} saved at step {step+1}/{max_steps}; "
                          f"resubmit to continue")
                break
            if bcast(master and (time.time() - last_ckpt) >= args.ckpt_secs):
                save_all(step + 1)
                last_ckpt = time.time()
                if master:
                    print(f"[ckpt] {tag} step {step+1}/{max_steps}")

    # Downstream evals and the run record, rank 0 only, and only when the run
    # actually finished (a walltime stop keeps the checkpoint for the next job)
    if master and not stopped_early:
        hs = lb = None
        if not diverged:
            hs = eval_hellaswag(raw_model, args.hellaswag, device, enc,
                                limit=args.hellaswag_limit or None)
            lb = eval_lambada(raw_model, args.lambada, device, enc,
                              limit=args.lambada_limit or None)
        best = min((h["val_loss"] for h in val_hist), default=float("nan"))

        # Diagnostic attention metrics on one validation batch, eager and off
        # the Flash path, for the token-level counterpart of the char probes
        ent_m, gap_m = float("nan"), float("nan")
        if not diverged and args.mode in ("qk", "std", "rmsnorm_qk"):
            probe = ShardLoader(args.data, "val", 2, args.block_size, 0, 1, k=1)
            px, _ = probe.next_batch()
            px = px.to(device)
            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda" and AUTOCAST):
                ent_m, gap_m = raw_model.attention_metrics(px)

        rec = dict(script="train_gpt2", model=args.model, mode=args.mode, p=args.p,
                   fold=args.fold, seed=args.seed, world=world,
                   total_tokens=args.total_tokens, max_steps=max_steps,
                   stop_step=last_step,
                   impl_version=ATTN_IMPL_VERSION, init_version=ATTN_INIT_VERSION,
                   ika_version=IKA_IMPL_VERSION,
                   best_val_loss=best,
                   attn_entropy=ent_m, attn_logit_gap=gap_m,
                   grad_norm_mean=gn_sum / gn_n if gn_n else float("nan"),
                   hellaswag_acc=hs, lambada_acc=lb,
                   diverged=diverged, wall_s=time.time() - t_start, val_history=val_hist)
        os.makedirs(args.out, exist_ok=True)

        # Atomic write: the rename lands the full record or nothing, so the
        # skip check never sees a half-written file
        tmp = rec_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=2)
        os.replace(tmp, rec_path)
        print(f"[done] {tag} best_val={best:.4f} hellaswag={hs} lambada={lb}")

    # A finished run drops the resume point; a stopped or killed one keeps it.
    # Deliberately after the record, so a job killed during the downstream evals
    # is recoverable: the next job resumes at max_steps and redoes only the evals
    if use_ckpt and not stopped_early:
        for r in range(world):
            try:
                os.remove(resume_path(r))
            except OSError:
                pass
        if master:
            try:
                os.remove(ckpt_path)
            except OSError:
                pass

    if ddp:
        dist.destroy_process_group()
    if stopped_early:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
