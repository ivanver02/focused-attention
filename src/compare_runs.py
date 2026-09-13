"""
Compare in-flight runs against already-finished ones on the same token axis.

Finished runs come from their JSON records (full val_history); live runs are
stitched from the Slurm logs. The table projects each live run's final loss from
its current gap to the finished curve, so you can predict where it lands.

    python src/compare_runs.py --records runs_gpt2_10B_EqualStart --logs logs \
        --mode qk --p 2 4 --out figures_compare
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from smooth_val import load as load_live, plabel

try:
    from scipy import stats as _stats
except ImportError:
    _stats = None


def norm_p(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return float("nan")
    return float("inf") if p >= 1e6 else p


def load_done(dirs, modes, pset):
    by = defaultdict(dict)
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                with open(f) as fh:
                    r = json.load(fh)
            except (OSError, ValueError):
                continue
            vh = r.get("val_history") or []
            if not vh:
                continue
            mode, p = r.get("mode"), norm_p(r.get("p"))
            if modes and mode not in modes:
                continue
            if pset is not None and p not in pset:
                continue
            eff = r.get("total_tokens", 0) / r["max_steps"] if r.get("max_steps") else 131072
            x = np.array([h.get("step", h.get("iter", 0)) for h in vh]) * eff / 1e9
            y = np.array([h["val_loss"] for h in vh])
            by[(mode, p)][r.get("seed", 0)] = (x, y, os.path.basename(d))
    return by


def load_live_series(log_dir, modes, pset):
    by = defaultdict(dict)
    for f, x, y in load_live(log_dir, include_finished=False):
        mode, p, seed = f["meta"][1], f["meta"][2], f["meta"][4]
        if modes and mode not in modes:
            continue
        if pset is not None and p not in pset:
            continue
        by[(mode, p)][seed] = (x, y, f["job"])
    return by


def interp_at(x, y, t):
    return float(np.interp(t, x, y)) if x[0] <= t <= x[-1] else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--records", nargs="*", default=None)
    ap.add_argument("--mode", action="append", default=None)
    ap.add_argument("--p", type=float, nargs="*", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.p is not None:
        args.p = [float("inf") if p >= 1e6 else p for p in args.p]

    done = load_done(args.records or [], args.mode, args.p)
    live = load_live_series(args.logs, args.mode, args.p)
    keys = sorted(set(done) | set(live))

    print(f"{'mode':>5} {'p':>4} {'live tok':>8} {'live best':>9} "
          f"{'done@tok':>9} {'done best':>9} {'gap':>7} {'proj final':>10}")
    print("-" * 72)
    for key in keys:
        mode, p = key
        dl = done.get(key, {})
        lv = live.get(key, {})
        if not lv:
            dlx = np.mean([x for x, _, _ in dl.values()], axis=0)
            dly = np.mean([y for _, y, _ in dl.values()], axis=0)
            print(f"{mode:>5} {plabel(p):>4} {'-':>8} {'-':>9} {'-':>9} "
                  f"{dly.min():>9.4f} {'-':>7} {'-':>10}")
            continue
        lx = np.mean([x for x, _, _ in lv.values()], axis=0)
        ly = np.mean([y for _, y, _ in lv.values()], axis=0)
        tok, lbest = float(lx[-1]), float(ly.min())
        if dl:
            dx = np.mean([x for x, _, _ in dl.values()], axis=0)
            dy = np.mean([y for _, y, _ in dl.values()], axis=0)
            dat = interp_at(dx, dy, tok)
            dfin = float(dy.min())
            gap = lbest - dat
            proj = dfin + gap
        else:
            dat = dfin = gap = proj = float("nan")
        print(f"{mode:>5} {plabel(p):>4} {tok:>7.2f}B {lbest:>9.4f} "
              f"{dat:>9.4f} {dfin:>9.4f} {gap:>+7.4f} {proj:>10.4f}")

    print(f"\n=== live vs done at the live token, paired by seed "
          f"(gap = live - done, negative means the live run is better) ===")
    head2 = (f"{'mode':>5} {'p':>4} {'n':>3} {'liveBest':>9} {'done@T':>9} "
             f"{'meanGap':>8} {'95% CI':>19} {'t':>7} {'p':>8}")
    print(head2)
    print("-" * len(head2))
    for key in keys:
        mode, p = key
        dl, lv = done.get(key, {}), live.get(key, {})
        lb, db = [], []
        for s in sorted(set(dl) & set(lv)):
            lx, ly, _ = lv[s]
            dx, dy, _ = dl[s]
            mask = dx <= lx[-1] + 1e-6
            if mask.sum() == 0:
                continue
            lb.append(float(ly.min()))
            db.append(float(dy[mask].min()))
        if not lb:
            continue
        d = np.array(lb) - np.array(db)
        n = d.size
        mean = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        tc = float(_stats.t.ppf(0.975, n - 1)) if _stats and n > 1 else 0.0
        t = pval = float("nan")
        if _stats and n > 1:
            res = _stats.ttest_rel(lb, db)
            t, pval = float(res.statistic), float(res.pvalue)
        print(f"{mode:>5} {plabel(p):>4} {n:>3} {np.mean(lb):>9.4f} {np.mean(db):>9.4f} "
              f"{mean:>+8.4f} [{mean - tc * se:+.4f}, {mean + tc * se:+.4f}] "
              f"{t:>7.3f} {pval:>8.4f}")

    if args.out is None:
        return
    os.makedirs(args.out, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    ps = sorted({k[1] for k in keys})
    colors = {p: c for p, c in zip(ps, plt.cm.tab10.colors)}

    def mean_curve(store):
        arrs = [x for x, _, _ in store.values()]
        if len(arrs) < 2 or len({len(a) for a in arrs}) > 1:
            return None
        return np.mean(arrs, axis=0), np.mean([y for _, y, _ in store.values()], axis=0)

    for ax in axes:
        for key in keys:
            mode, p = key
            for store, ls in ((done.get(key, {}), "--"), (live.get(key, {}), "-")):
                if not store:
                    continue
                for x, y, _ in store.values():
                    ax.plot(x, y, color=colors[p], ls=ls, lw=0.8, alpha=0.25)
                mc = mean_curve(store)
                if mc:
                    ax.plot(mc[0], mc[1], color=colors[p], ls=ls, lw=2.3)

    allstore = [s for k in keys for s in (done.get(k, {}), live.get(k, {})) if s]
    ymin = min(np.mean([y for _, y, _ in s.values()], axis=0).min() for s in allstore)
    axes[0].set_ylim(ymin - 0.05, ymin + 0.7)
    axes[0].set_xlim(left=0)
    axes[0].set_title("Full")

    live_max = max((x[-1] for k in live for x, _, _ in live[k].values()), default=1.0)
    zx = live_max * 1.10
    zy = [v for s in allstore for x, y, _ in s.values()
          for xi, v in zip(x, y) if xi <= zx]
    if zy:
        axes[1].set_ylim(min(zy) - 0.03, max(zy) + 0.03)
    axes[1].set_xlim(0, zx)
    axes[1].set_title(f"Zoom to live (<= {live_max:.2f}B)")

    for ax in axes:
        ax.set_xlabel("Tokens (billions)")
        ax.set_ylabel("Validation loss")
    handles = [Line2D([0], [0], color=colors[p], lw=2.3, label=f"$p$={plabel(p)}") for p in ps]
    handles += [Line2D([0], [0], color="#444444", lw=2.0, ls="-", label="live"),
                Line2D([0], [0], color="#444444", lw=2.0, ls="--", label="done")]
    axes[1].legend(handles=handles, fontsize=9)
    fig.tight_layout()
    out = os.path.join(args.out, "fig_compare.pdf")
    for ext in (".pdf", ".png"):
        fig.savefig(out.replace(".pdf", ext), dpi=200, bbox_inches="tight")
    print(f"\nwrote {out[:-4]}.pdf/png")


if __name__ == "__main__":
    main()
