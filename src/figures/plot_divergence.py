# Plot training instability from raw Slurm logs, for runs that never wrote a
# JSON record (diverged/unfinished). Shows validation loss and pre-clip
# gradient norm vs step, so a loss/gradient explosion is visible even when the
# run was stopped part way.

"""
  python -m src.figures.plot_divergence logs_divergence/ figures_divergence/
"""

import argparse, glob, os, re
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RUN_RE = re.compile(r"run:\s*model=(\S+)\s+mode=(\S+)\s+p=(\S+)\s+fold=(\d+)\s+seed=(\d+)")
STEP_RE = re.compile(r"^step (\d+)/\d+ val ([0-9.]+) gradnorm ([0-9.]+)")


def plabel(p):
    return r"$\infty$" if p == float("inf") else f"{p:g}"


def parse(fp):
    meta, rows = None, []
    with open(fp, errors="ignore") as f:
        for line in f:
            if meta is None:
                m = RUN_RE.search(line)
                if m:
                    p = float(m.group(3))
                    if p >= 1e6:
                        p = float("inf")
                    meta = (m.group(1), m.group(2), p, int(m.group(4)), int(m.group(5)))
            m = STEP_RE.match(line)
            if m:
                rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    return meta, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--mode", default="std")
    ap.add_argument("--tag", default="",
                    help="suffix for the output name, keeps earlier figures intact")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    merged = defaultdict(list)
    for fp in glob.glob(os.path.join(args.log_dir, "*.out")):
        meta, rows = parse(fp)
        if meta and rows and meta[1] == args.mode:
            merged[meta].extend(rows)

    if not merged:
        raise SystemExit(f"no {args.mode} runs parsed in {args.log_dir}")

    colors = {2.0: "#1f77b4", 8.0: "#e07b39", float("inf"): "#d62728"}

    def col(p):
        return colors.get(p, "#7f7f7f")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ps = sorted({k[2] for k in merged})
    for key, rows in merged.items():
        _, _, p, _, _ = key
        rows = sorted(rows)
        s = [r[0] for r in rows]
        v = [r[1] for r in rows]
        g = [r[2] for r in rows]
        axes[0].plot(s, v, color=col(p), linewidth=1.2, alpha=0.8)
        axes[1].plot(s, np.maximum(g, 1e-3), color=col(p), linewidth=1.2, alpha=0.8)

    axes[1].axhline(100, color="#999999", ls="--", linewidth=0.9, zorder=0)

    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Validation loss")
    axes[0].set_title(f"Validation loss ({args.mode})")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Grad norm (pre-clip)")
    axes[1].set_yscale("log")
    axes[1].set_title(f"Gradient norm ({args.mode})")

    handles = [Line2D([0], [0], color=col(p), lw=2.2, label=f"$p$={plabel(p)}") for p in ps]
    axes[0].legend(handles=handles, fontsize=9)
    fig.suptitle("Divergence at high $p$ (raw logs, truncated runs included)", y=1.02)
    fig.tight_layout()
    stem = f"fig_divergence_{args.mode}{args.tag}"
    for ext in (".pdf", ".png"):
        fig.savefig(os.path.join(args.out_dir, stem + ext),
                    dpi=200, bbox_inches="tight")
    print(f"wrote {stem}.pdf/png "
          f"({len(merged)} runs, ps={[plabel(p) for p in ps]})")


if __name__ == "__main__":
    main()
