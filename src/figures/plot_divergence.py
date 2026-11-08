# Validation loss and gradient norm of the diverging runs of standard scaling

"""
  python -m src.figures.plot_divergence results/gpt2-small_divergence figures/       --panels loss --stem fig_divergence_std_loss
"""

import argparse, glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plabel(p):
    return r"$\infty$" if p == float("inf") else f"{p:g}"


MODE_WORD = {"std": "standard scaling", "qk": "query--key normalization",
             "rmsnorm_qk": "RMSNorm on queries and keys"}


def model_label(name):
    if name.startswith("gpt2-"):
        return name.replace("gpt2-", "GPT-2 ", 1)
    if name.startswith("gpt2"):
        return name.replace("gpt2", "GPT-2", 1)
    return name


def parse(fp):
    """(model, mode, p, fold, seed) and the (step, val_loss, grad_norm) rows of a record"""
    with open(fp) as f:
        r = json.load(f)
    p = float("inf") if r["p"] >= 1e6 else float(r["p"])
    meta = (r["model"], r["mode"], p, r["fold"], r["seed"])
    rows = [(h["step"], h["val_loss"], h["grad_norm"]) for h in r["val_history"]]
    return meta, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--mode", default="std")
    ap.add_argument("--tag", default="",
                    help="suffix for the output file name")
    ap.add_argument("--panels", default="loss,grad",
                    help="which panels to draw: loss, grad, or both")
    ap.add_argument("--stem", default="",
                    help="override the output file name")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    merged = defaultdict(list)
    for fp in glob.glob(os.path.join(args.run_dir, "*.json")):
        meta, rows = parse(fp)
        if meta and rows and meta[1] == args.mode:
            merged[meta].extend(rows)

    if not merged:
        raise SystemExit(f"no {args.mode} runs found in {args.run_dir}")

    colors = {2.0: "#1f77b4", 8.0: "#e07b39", float("inf"): "#d62728"}

    def col(p):
        return colors.get(p, "#7f7f7f")

    # Title context: which model, and how far the runs got. The effective batch
    # of the token-level campaign is 131,072 tokens per step.
    word = MODE_WORD.get(args.mode, args.mode)
    model = model_label(sorted({k[0] for k in merged})[0])
    max_step = max(r[0] for rows in merged.values() for r in rows)
    toks = max_step * 131072
    head = (f"{model}, up to {toks / 1e9:.0f}B tokens" if toks >= 1e9
            else f"{model}, up to {toks / 1e6:.0f}M tokens")

    panels = [s.strip() for s in args.panels.split(",") if s.strip()]
    if len(panels) == 2:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
        ax_loss, ax_grad = axes
    elif panels == ["loss"]:
        fig, ax_loss = plt.subplots(figsize=(6.2, 4.2))
        ax_grad = None
    elif panels == ["grad"]:
        fig, ax_grad = plt.subplots(figsize=(6.2, 4.2))
        ax_loss = None
    else:
        raise SystemExit(f"unsupported --panels {args.panels!r}")

    ps = sorted({k[2] for k in merged})
    # Runs drawn by exponent and seed, so the larger exponents stay on top
    for key, rows in sorted(merged.items(), key=lambda kv: (kv[0][2], kv[0][4])):
        _, _, p, _, _ = key
        rows = sorted(rows)
        s = [r[0] for r in rows]
        v = [r[1] for r in rows]
        g = [r[2] for r in rows]
        if ax_loss is not None:
            ax_loss.plot(s, v, color=col(p), linewidth=1.2, alpha=0.8)
        if ax_grad is not None:
            ax_grad.plot(s, np.maximum(g, 1e-3), color=col(p), linewidth=1.2,
                         alpha=0.8)

    handles = [Line2D([0], [0], color=col(p), lw=2.2, label=f"$p$={plabel(p)}") for p in ps]

    if ax_loss is not None:
        ax_loss.set_xlabel("Step")
        ax_loss.set_ylabel("Validation loss")
        ax_loss.set_title(head + f": validation loss of {word} at high $p$")
        ax_loss.legend(handles=handles, fontsize=9)
    if ax_grad is not None:
        ax_grad.axhline(100, color="#999999", ls="--", linewidth=0.9, zorder=0)
        ax_grad.set_xlabel("Step")
        ax_grad.set_ylabel("Grad norm (pre-clip)")
        ax_grad.set_yscale("log")
        ax_grad.set_title(head + f": gradient norm of {word} at high $p$")

    if len(panels) == 2:
        fig.suptitle("Divergence at high $p$", y=1.02)
    fig.tight_layout()
    stem = args.stem or f"fig_divergence_{args.mode}{args.tag}"
    for ext in (".pdf", ".png"):
        fig.savefig(os.path.join(args.out_dir, stem + ext),
                    dpi=200, bbox_inches="tight")
    print(f"wrote {stem}.pdf/png "
          f"({len(merged)} runs, ps={[plabel(p) for p in ps]})")


if __name__ == "__main__":
    main()
