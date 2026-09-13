# Paired significance analysis over the run records

"""
Compares every p against the Euclidean baseline p=2 within each family,
using paired tests over the shared (fold, seed) units: run r(p, fold, seed)
and r(p=2, fold, seed) form a matched pair, so the variance between folds
drops out of the test. Reports Wilcoxon and paired t, Cohen's d_z, 95% CIs,
a one-sided sign test and a Holm-Bonferroni correction across the family of
comparisons. Runs flagged lr_override belong to the LR stability sweep and
are reported in a separate divergence panel.

  python -m src.stats.stats_analysis runs/ > stats_report.txt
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

    # Normalize into the canonical char_level schema: train_gpt2 writes "model" instead of
    # "arch", and both harnesses store the max metric as 1e9
    for r in recs:
        if "arch" not in r and "model" in r:
            r["arch"] = r["model"]
        if r["p"] >= 1e6:
            r["p"] = float("inf")
    return recs


def paired(recs, arch, mode, p, baseline=2.0):
    """
    Matched (test_p, baseline) losses keyed by (fold, seed)

    baseline is the reference exponent each p is tested against. LR sweep
    runs are excluded so they cannot contaminate the paired tests
    """
    key = lambda r: (r["fold"], r["seed"])
    A = {key(r): r["best_val_loss"] for r in recs
         if r["arch"] == arch and r["mode"] == mode and r["p"] == p
         and not r["diverged"] and not r.get("lr_override", False)}
    B = {key(r): r["best_val_loss"] for r in recs
         if r["arch"] == arch and r["mode"] == mode and r["p"] == baseline
         and not r["diverged"] and not r.get("lr_override", False)}
    common = sorted(set(A) & set(B))
    return np.array([A[k] for k in common]), np.array([B[k] for k in common])


def cohens_dz(diff):
    return diff.mean() / (diff.std(ddof=1) + 1e-12)


def analyze(recs):
    # One family of comparisons per (arch, mode), 
    # with every p tested against the shared p=2 runs
    archs = sorted({r["arch"] for r in recs})
    for arch in archs:
        for mode in ["std", "qk", "rmsnorm_qk"]:
            ps = sorted({r["p"] for r in recs
                         if r["arch"] == arch and r["mode"] == mode and r["p"] != 2.0})
            rows, pvals = [], []
            for p in ps:
                a, b = paired(recs, arch, mode, p)
                if len(a) < 3:
                    continue
                diff = b - a  # If it is positive, p improves over p=2

                # Wilcoxon as the nonparametric test, paired t as a cross-check, 
                # plus a one-sided sign test on how many units improve
                try:
                    w_stat, w_p = stats.wilcoxon(a, b)

                except ValueError:
                    w_p = float("nan")
                t_stat, t_p = stats.ttest_rel(b, a)
                dz = cohens_dz(diff)

                ci = stats.t.interval(0.95, len(diff) - 1,
                                      loc=diff.mean(),
                                      scale=stats.sem(diff)) if len(diff) > 1 else (float("nan"),) * 2
                n_pos = int((diff > 0).sum())
                sign_p = stats.binomtest(n_pos, int((diff != 0).sum()), 0.5,
                                         alternative="greater").pvalue \
                    if (diff != 0).any() else float("nan")
                
                rows.append(dict(p=p, n=len(diff), mean_impr=diff.mean(),
                                 ci_lo=ci[0], ci_hi=ci[1], dz=dz,
                                 wilcoxon_p=w_p, ttest_p=t_p, sign_p=sign_p))
                pvals.append(t_p)

            # Holm-Bonferroni across the p-comparisons of this family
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
                  f"{'d_z':>6} {'wilcox':>8} {'t-test':>8} {'sign':>7} {'Holm':>8}")
            
            for row, hp in zip(rows, holm):
                ci = f"[{row['ci_lo']:+.4f},{row['ci_hi']:+.4f}]"
                star = "*" if hp < 0.05 else " "
                plabel = "inf" if math.isinf(row["p"]) else f"{row['p']:g}"

                print(f"{plabel:>12} {row['n']:>3} {row['mean_impr']:>+9.4f} "
                      f"{ci:>20} {row['dz']:>6.2f} {row['wilcoxon_p']:>8.4f} "
                      f"{row['ttest_p']:>8.4f} {row['sign_p']:>7.4f} {hp:>7.4f}{star}")


def summary_table(recs):
    """Mean +/- std best val loss and mean attention entropy per config"""
    agg = defaultdict(list)
    ent = defaultdict(list)

    for r in recs:
        if r["diverged"] or r.get("lr_override", False):
            continue
        k = (r["arch"], r["mode"], r["p"])
        agg[k].append(r["best_val_loss"])
        if not math.isnan(r.get("attn_entropy", float("nan"))):
            ent[k].append(r["attn_entropy"])

    print("\n=== aggregate best validation loss (mean +/- std over folds x seeds) ===")
    print(f"{'arch':>10} {'mode':>10} {'p':>6} {'n':>3} {'mean':>9} {'std':>8} {'entropy':>9}")

    for k in sorted(agg):
        v = np.array(agg[k])
        e = np.array(ent[k]) if ent[k] else np.array([float('nan')])
        print(f"{k[0]:>10} {k[1]:>10} {k[2]:>6} {len(v):>3} "
              f"{v.mean():>9.4f} {v.std(ddof=1):>8.4f} {e.mean():>9.3f}")


def lr_stability(recs):
    """
    LR stability study: diverged count and best loss per learning rate

    Includes the main grid runs at p in {2, 4} under the default LR as the
    reference point, plus every --lr override, so the panel spans the full
    sweep.
    """
    agg = defaultdict(list)

    for r in recs:
        if r["arch"] != "nanogpt" or r["mode"] not in ("qk", "std"):
            continue
        if not (r.get("lr_override") or r["p"] in (2, 4)):
            continue
        agg[(r["mode"], float(r["p"]), float(r["lr"]))].append(r)

    if not agg:
        return
    print("\n=== LR-stability sub-study (nanogpt): diverged count / best loss vs LR ===")
    print(f"{'mode':>6} {'p':>5} {'lr':>9} {'n':>3} {'diverged':>9} {'best_loss':>10}")

    for (mode, p, lr) in sorted(agg):
        rs = agg[(mode, p, lr)]
        nd = sum(1 for r in rs if r["diverged"])
        vals = [r["best_val_loss"] for r in rs if not r["diverged"]]
        bl = f"{min(vals):.4f}" if vals else "n/a"
        print(f"{mode:>6} {p:>5} {lr:>9.1e} {len(rs):>3} {nd:>9} {bl:>10}")


def downstream_table(recs):
    """Zero-shot HellaSwag / LAMBADA accuracy per config and paired gain vs p=2."""
    means = defaultdict(lambda: defaultdict(list))
    units = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in recs:
        if r["diverged"] or r.get("lr_override", False):
            continue
        for key in ("hellaswag_acc", "lambada_acc"):
            v = r.get(key)
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
                continue
            means[(r["arch"], r["mode"], r["p"])][key].append(v)
            units[(r["arch"], r["mode"], key)][r["p"]][(r["fold"], r["seed"])] = v

    if not means:
        return

    def pl(p):
        return "inf" if math.isinf(p) else f"{p:g}"

    print("\n=== downstream zero-shot accuracy (mean over runs) ===")
    print(f"{'arch':>10} {'mode':>10} {'p':>6} {'n':>3} {'HellaSwag':>10} {'LAMBADA':>9}")
    for k in sorted(means, key=lambda k: (k[0], k[1], 1e9 if math.isinf(k[2]) else k[2])):
        hs = means[k].get("hellaswag_acc", [])
        lb = means[k].get("lambada_acc", [])
        hsm = f"{np.mean(hs):.4f}" if hs else "-"
        lbm = f"{np.mean(lb):.4f}" if lb else "-"
        print(f"{k[0]:>10} {k[1]:>10} {pl(k[2]):>6} {len(hs) or len(lb):>3} {hsm:>10} {lbm:>9}")

    print("\n=== downstream: improvement vs p=2 (paired by fold, seed) ===")
    print(f"{'arch':>10} {'mode':>10} {'p':>6} {'n':>3} {'dHellaSwag':>11} {'dLAMBADA':>10}")
    for arch in sorted({k[0] for k in means}):
        for mode in sorted({k[1] for k in means if k[0] == arch}):
            ps = sorted({k[2] for k in means if k[0] == arch and k[1] == mode and k[2] != 2.0},
                        key=lambda p: 1e9 if math.isinf(p) else p)
            for p in ps:
                cells, n = [], 0
                for key in ("hellaswag_acc", "lambada_acc"):
                    byp = units[(arch, mode, key)]
                    if 2.0 in byp and p in byp:
                        common = sorted(set(byp[2.0]) & set(byp[p]))
                        if common:
                            d = np.mean([byp[p][c] - byp[2.0][c] for c in common])
                            cells.append(f"{d:+.4f}")
                            n = max(n, len(common))
                            continue
                    cells.append("-")
                print(f"{arch:>10} {mode:>10} {pl(p):>6} {n:>3} {cells[0]:>11} {cells[1]:>10}")


if __name__ == "__main__":
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "runs"
    recs = load(run_dir)

    if not recs:
        sys.exit(f"no JSON records found in {run_dir}")
        
    summary_table(recs)
    analyze(recs)
    lr_stability(recs)
    downstream_table(recs)
