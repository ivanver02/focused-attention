"""
Smoothed validation metric, robust to the single-point spikes that make the
plain minimum misleading.

Metric: the minimum of a centered moving median of val loss over --window
consecutive evals (a median rejects isolated spikes that a moving average would
leak), computed on the token range common to the compared runs (so configs are
compared at the same budget). smEnd is that median at the end of the range,
i.e. the current smoothed level.

    python src/smooth_val.py logs --mode qk --p 2 4
    python src/smooth_val.py logs --mode qk --p 2 4 --at-tokens 2.0 --per-run
    python src/smooth_val.py logs --include-finished --mode std --p 2 8 1e9

Reads the live Slurm logs and stitches requeue chunks like watch_runs; by
default only jobs still in squeue are used.
"""

import argparse
import glob
import os
from collections import defaultdict

import numpy as np

from watch_runs import parse, chain, running_ids

try:
    from scipy import stats as _stats
except ImportError:
    _stats = None


def plabel(p):
    return "inf" if p == float("inf") else f"{p:g}"


def rolling_median(y, window):
    y = np.asarray(y, dtype=float)
    n = y.size
    if n == 0:
        return y
    if window % 2 == 0:
        window += 1
    if n < window:
        window = n if n % 2 == 1 else n - 1
    half = window // 2
    if half == 0:
        return y
    pad = np.pad(y, half, mode="edge")
    return np.array([np.median(pad[i:i + window]) for i in range(n)])


def load(log_dir, include_finished):
    files = [r for r in (parse(p) for p in glob.glob(os.path.join(log_dir, "*.out")))
             if r is not None]
    by_meta = defaultdict(list)
    for r in files:
        by_meta[r["meta"]].append(r)
    live = None if include_finished else running_ids()
    heads = [f for f in files if live is None or f["job"] in live]
    chains = [(h,) + chain(h, by_meta) for h in heads]
    covered = {q for _, _, _, linked in chains for q in linked[1:]}
    out = []
    for f, rows, _, _ in chains:
        if f["path"] in covered:
            continue
        x = np.array([r[0] * f["budget"][1] / 1e9 for r in rows])
        y = np.array([r[1] for r in rows])
        out.append((f, x, y))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir")
    ap.add_argument("--mode", action="append", default=None)
    ap.add_argument("--p", type=float, nargs="*", default=None)
    ap.add_argument("--window", type=int, default=11, help="evals in the moving median")
    ap.add_argument("--at-tokens", type=float, default=None,
                    help="cap the common budget (billions), e.g. 2.0")
    ap.add_argument("--jobs", nargs="*", default=None,
                    help="restrict to these job ids (separates LR batches sharing meta)")
    ap.add_argument("--baseline", type=float, default=None,
                    help="paired t-test of each p against this one, across seeds")
    ap.add_argument("--include-finished", action="store_true")
    ap.add_argument("--per-run", action="store_true")
    args = ap.parse_args()
    if args.p is not None:
        args.p = [float("inf") if p >= 1e6 else p for p in args.p]

    jobs = set(args.jobs) if args.jobs else None
    runs = [(f, x, y) for f, x, y in load(args.log_dir, args.include_finished)
            if (not args.mode or f["meta"][1] in args.mode)
            and (args.p is None or f["meta"][2] in args.p)
            and (jobs is None or f["job"] in jobs)]
    if not runs:
        raise SystemExit("no runs match those filters")

    tmax = min(x[-1] for _, x, _ in runs)
    if args.at_tokens is not None:
        tmax = min(tmax, args.at_tokens)
    step_b = np.median(np.diff(runs[0][1])) if runs[0][1].size > 1 else float("nan")

    print(f"window = {args.window} evals (~{args.window * step_b:.2f}B tokens), "
          f"common budget = {tmax:.2f}B")

    groups = defaultdict(list)
    for f, x, y in runs:
        mask = x <= tmax + 1e-9
        if mask.sum() < 2:
            continue
        smooth = rolling_median(y[mask], args.window)
        raw = float(y[mask].min())
        smb = float(smooth.min())
        sme = float(smooth[-1])
        groups[(f["meta"][1], f["meta"][2])].append((f, raw, smb, sme, x[mask][-1]))
        if args.per_run:
            print(f"  {f['job']:>8} {f['meta'][1]:>5} {plabel(f['meta'][2]):>4} "
                  f"s{f['meta'][4]} {x[mask][-1]:>5.2f}B  raw={raw:.4f}  "
                  f"smBest={smb:.4f}  smEnd={sme:.4f}")

    header = (f"{'mode':>6} {'p':>5} {'n':>3} {'tokens':>7} {'rawBest':>9} "
              f"{'smBest':>9} {'std':>7} {'smEnd':>8} {'std':>7}")
    print(header)
    print("-" * len(header))
    for key in sorted(groups):
        rows = groups[key]
        raw = np.array([r[1] for r in rows])
        smb = np.array([r[2] for r in rows])
        sme = np.array([r[3] for r in rows])
        tok = np.mean([r[4] for r in rows])
        d1 = lambda a: a.std(ddof=1) if a.size > 1 else 0.0
        print(f"{key[0]:>6} {plabel(key[1]):>5} {len(rows):>3} {tok:>6.2f}B "
              f"{raw.mean():>9.4f} {smb.mean():>9.4f} {d1(smb):>7.4f} "
              f"{sme.mean():>8.4f} {d1(sme):>7.4f}")

    if args.baseline is None:
        return
    if _stats is None:
        print("\n[paired test skipped: scipy not available]")
        return
    print(f"\n=== paired smBest vs p={plabel(args.baseline)} "
          f"(diff = base - p, positive means p better) ===")
    head = (f"{'mode':>6} {'p':>5} {'n':>3} {'meanDiff':>9} {'95% CI':>19} "
            f"{'t':>7} {'p':>8}")
    print(head)
    print("-" * len(head))
    for mode in sorted({k[0] for k in groups}):
        byp = {p: {r[0]["meta"][4]: r[2] for r in groups[(mode, p)]}
               for (m, p) in groups if m == mode}
        if args.baseline not in byp:
            continue
        base = byp[args.baseline]
        for p in sorted(byp):
            if p == args.baseline:
                continue
            seeds = sorted(set(base) & set(byp[p]))
            if len(seeds) < 2:
                continue
            a = np.array([base[s] for s in seeds])
            b = np.array([byp[p][s] for s in seeds])
            diff = a - b
            mean, se = diff.mean(), diff.std(ddof=1) / np.sqrt(diff.size)
            tc = _stats.t.ppf(0.975, diff.size - 1)
            res = _stats.ttest_rel(a, b)
            print(f"{mode:>6} {plabel(p):>5} {diff.size:>3} {mean:>+9.4f} "
                  f"[{mean - tc * se:+.4f}, {mean + tc * se:+.4f}] "
                  f"{res.statistic:>7.3f} {res.pvalue:>8.4f}")


if __name__ == "__main__":
    main()
