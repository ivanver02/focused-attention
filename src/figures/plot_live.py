"""
Validation loss vs tokens for the in-flight runs, stitching requeue chunks.

    python -m src.figures.plot_live logs figures_live --mode qk --p 2 4
    python -m src.figures.plot_live logs figures_live --mode std --p 2 8 1e9

One thin line per seed, a thick mean line, and markers at the 2B budget. The
y axis is clipped around the best loss so the late curve stays readable.
"""

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.common.logs import parse, chain, running_ids


def plabel(p):
    return r"$\infty$" if p == float("inf") else f"{p:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir")
    ap.add_argument("out")
    ap.add_argument("--mode", action="append", default=None,
                    help="restrict to a mode, repeatable")
    ap.add_argument("--p", type=float, nargs="*", default=None,
                    help="restrict to these p values (1e9 reads as inf)")
    ap.add_argument("--ymin", type=float, default=None)
    ap.add_argument("--ymax", type=float, default=None)
    ap.add_argument("--include-finished", action="store_true",
                    help="plot every log, not just the jobs still in squeue")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = [r for r in (parse(p) for p in glob.glob(os.path.join(args.log_dir, "*.out")))
             if r is not None]
    by_meta = defaultdict(list)
    for r in files:
        by_meta[r["meta"]].append(r)

    live = None if args.include_finished else running_ids()
    heads = [f for f in files if live is None or f["job"] in live]
    chains = [(h,) + chain(h, by_meta) for h in heads]
    covered = {q for _, _, _, linked in chains for q in linked[1:]}

    series = defaultdict(list)
    for f, rows, _, _ in chains:
        if f["path"] in covered:
            continue
        model, mode, p, fold, seed = f["meta"]
        if args.mode and mode not in args.mode:
            continue
        if args.p is not None and p not in args.p:
            continue
        x = np.array([r[0] * f["budget"][1] / 1e9 for r in rows])
        y = np.array([r[1] for r in rows])
        series[(mode, p, seed)].append((x, y))

    if not series:
        raise SystemExit("nothing to plot for those filters")

    ps = sorted({k[1] for k in series})
    colors = {p: c for p, c in zip(ps, plt.cm.tab10.colors)}
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ylo, yhi = np.inf, -np.inf
    handles = []
    for p in ps:
        runs = [r for (m, pp, s), rr in series.items() if pp == p for r in rr]
        for x, y in runs:
            ax.plot(x, y, color=colors[p], lw=0.8, alpha=0.30)
        lo = max(x[0] for x, _ in runs)
        hi = min(x[-1] for x, _ in runs)
        grid = np.linspace(lo, hi, 400)
        mean = np.mean([np.interp(grid, x, y) for x, y in runs], axis=0)
        ax.plot(grid, mean, color=colors[p], lw=2.4)
        ylo, yhi = min(ylo, mean.min()), max(yhi, mean.max())
        handles.append(Line2D([0], [0], color=colors[p], lw=2.4,
                              label=f"$p$={plabel(p)}"))

    lo = args.ymin if args.ymin is not None else ylo - 0.05
    hi = args.ymax if args.ymax is not None else ylo + 0.9
    ax.set_ylim(lo, hi)
    ax.set_xlim(left=0)
    ax.axvline(2.0, color="#999999", ls="--", lw=0.9, zorder=0)
    ax.text(2.0, hi, " 2B", color="#666666", fontsize=8, va="top", ha="left")
    ax.set_xlabel("Tokens (billions)")
    ax.set_ylabel("Validation loss")
    title = "/".join(args.mode) if args.mode else "all"
    ax.set_title(f"Validation loss on FineWeb-Edu ({title})")
    ax.legend(handles=handles, fontsize=9)
    fig.tight_layout()
    out = os.path.join(args.out, "fig_live_loss.pdf")
    for ext in (".pdf", ".png"):
        fig.savefig(out.replace(".pdf", ext), dpi=200, bbox_inches="tight")
    print(f"wrote {out[:-4]}.pdf/png ({len(series)} series, ps={[plabel(p) for p in ps]})")


if __name__ == "__main__":
    main()
