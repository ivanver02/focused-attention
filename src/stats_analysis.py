"""
stats_analysis.py
=================
Turns the per-run JSON records into the significance analysis reviewer R1-3
asked for. For each (arch, mode) it compares every p against the Euclidean
baseline p=2 using PAIRED tests over the shared (fold, seed) units, reports
effect sizes and confidence intervals, and applies a Holm-Bonferroni
correction across the family of comparisons.

Pairing is valid because folds (and seeds) are identical across p by
construction, so run r(p=4, fold=k, seed=s) and r(p=2, fold=k, seed=s) form a
matched pair.

Usage:
  python stats_analysis.py runs/ > stats_report.txt
"""
import glob, json, sys, math
from collections import defaultdict
import numpy as np
from scipy import stats


def load(run_dir):
    recs = []
    for fp in glob.glob(f"{run_dir}/*.json"):
        with open(fp) as f:
            recs.append(json.load(f))
    return recs


def paired(recs, arch, mode, p, baseline=2.0):
    """Return matched arrays (test_p, baseline) keyed by (fold, seed)."""
    key = lambda r: (r["fold"], r["seed"])
    A = {key(r): r["best_val_loss"] for r in recs
         if r["arch"] == arch and r["mode"] == mode and r["p"] == p
         and not r["diverged"]}
    B = {key(r): r["best_val_loss"] for r in recs
         if r["arch"] == arch and r["mode"] == mode and r["p"] == baseline
         and not r["diverged"]}
    common = sorted(set(A) & set(B))
    return np.array([A[k] for k in common]), np.array([B[k] for k in common])


def cohens_dz(diff):
    return diff.mean() / (diff.std(ddof=1) + 1e-12)


def analyze(recs):
    archs = sorted({r["arch"] for r in recs})
    for arch in archs:
        for mode in ["std", "qk"]:
            ps = sorted({r["p"] for r in recs
                         if r["arch"] == arch and r["mode"] == mode and r["p"] != 2.0})
            rows, pvals = [], []
            for p in ps:
                a, b = paired(recs, arch, mode, p)
                if len(a) < 3:
                    continue
                diff = b - a                      # positive => p improves over p=2
                # Wilcoxon signed-rank (robust) + paired t as a cross-check
                try:
                    w_stat, w_p = stats.wilcoxon(a, b)
                except ValueError:
                    w_p = float("nan")
                t_stat, t_p = stats.ttest_rel(b, a)
                dz = cohens_dz(diff)
                ci = stats.t.interval(0.95, len(diff) - 1,
                                      loc=diff.mean(),
                                      scale=stats.sem(diff)) if len(diff) > 1 else (float("nan"),) * 2
                rows.append(dict(p=p, n=len(diff), mean_impr=diff.mean(),
                                 ci_lo=ci[0], ci_hi=ci[1], dz=dz,
                                 wilcoxon_p=w_p, ttest_p=t_p))
                pvals.append(t_p)
            # Holm-Bonferroni across the p-comparisons in this (arch, mode).
            order = np.argsort(pvals)
            m = len(pvals)
            holm = [None] * m
            for rank, idx in enumerate(order):
                holm[idx] = min(1.0, pvals[idx] * (m - rank))
            for i in range(1, m):  # enforce monotonicity
                j = order[i]
                holm[j] = max(holm[j], holm[order[i - 1]])
            print(f"\n=== {arch} / {mode} : each p vs p=2 (paired, n folds x seeds) ===")
            print(f"{'p':>5} {'n':>3} {'improv':>9} {'95% CI':>20} "
                  f"{'d_z':>6} {'wilcox':>8} {'t-test':>8} {'Holm':>8}")
            for row, hp in zip(rows, holm):
                ci = f"[{row['ci_lo']:+.4f},{row['ci_hi']:+.4f}]"
                star = "*" if hp < 0.05 else " "
                print(f"{row['p']:>5} {row['n']:>3} {row['mean_impr']:>+9.4f} "
                      f"{ci:>20} {row['dz']:>6.2f} {row['wilcoxon_p']:>8.4f} "
                      f"{row['ttest_p']:>8.4f} {hp:>7.4f}{star}")


def summary_table(recs):
    """Mean +/- std best val loss and mean attention entropy per config."""
    agg = defaultdict(list)
    ent = defaultdict(list)
    for r in recs:
        if r["diverged"]:
            continue
        k = (r["arch"], r["mode"], r["p"])
        agg[k].append(r["best_val_loss"])
        if not math.isnan(r.get("attn_entropy", float("nan"))):
            ent[k].append(r["attn_entropy"])
    print("\n=== aggregate best validation loss (mean +/- std over folds x seeds) ===")
    print(f"{'arch':>10} {'mode':>10} {'p':>6} {'n':>3} {'mean':>9} {'std':>8} {'entropy':>9}")
    for k in sorted(agg):
        v = np.array(agg[k]); e = np.array(ent[k]) if ent[k] else np.array([float('nan')])
        print(f"{k[0]:>10} {k[1]:>10} {k[2]:>6} {len(v):>3} "
              f"{v.mean():>9.4f} {v.std(ddof=1):>8.4f} {e.mean():>9.3f}")


if __name__ == "__main__":
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "runs"
    recs = load(run_dir)
    if not recs:
        sys.exit(f"no JSON records found in {run_dir}")
    summary_table(recs)
    analyze(recs)
