# Paired significance analysis over the run records

"""
Every p against p=2 within each family, and the gap between the families,
with paired tests by fold and seed and the Holm correction

  python -m src.stats.stats_analysis results/char
  python -m src.stats.stats_analysis results/gpt2-small_10B --metric smoothed
"""

import argparse, glob, json, math
from collections import defaultdict
import numpy as np
from scipy import stats


def smoothed_best(val_history, window=11):
    """Minimum of the centered moving median of a validation curve"""
    losses = np.array([h["val_loss"] for h in val_history], dtype=float)
    window = min(window, len(losses) if len(losses) % 2 else len(losses) - 1)
    half = window // 2
    padded = np.pad(losses, half, mode="edge")
    return float(min(np.median(padded[i:i + window]) for i in range(len(losses))))


def load(run_dir, metric="raw", window=11):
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

        # The smoothed score replaces the raw one, so every test below uses it
        if metric == "smoothed" and r.get("val_history"):
            r["best_val_loss"] = smoothed_best(r["val_history"], window)
    return recs


def paired(recs, arch, mode, p, baseline=2.0):
    """Losses of p and of the baseline exponent on the (fold, seed) units they share"""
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
    # One family of comparisons per (arch, mode), with every p tested against
    # the shared p=2 runs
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

                # Wilcoxon as the nonparametric test, paired t as a cross-check
                # and a one-sided sign test on how many units improve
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


def family_gap(recs):
    """Standard scaling minus query-key normalization at p=2, paired by fold and seed"""
    print("\n=== gap between the families at p=2 (std minus qk, paired) ===")
    print(f"{'arch':>12} {'n':>3} {'gap':>9} {'t':>7} {'t-test':>8}")

    for arch in sorted({r["arch"] for r in recs}):
        key = lambda r: (r["fold"], r["seed"])
        losses = {}
        for mode in ("qk", "std"):
            losses[mode] = {key(r): r["best_val_loss"] for r in recs
                            if r["arch"] == arch and r["mode"] == mode and r["p"] == 2.0
                            and not r["diverged"] and not r.get("lr_override", False)}

        # Only the units trained in both families enter the test
        common = sorted(set(losses["qk"]) & set(losses["std"]))
        if len(common) < 3:
            continue
        gap = np.array([losses["std"][k] - losses["qk"][k] for k in common])
        t_stat, t_p = stats.ttest_1samp(gap, 0.0)
        print(f"{arch:>12} {len(gap):>3} {gap.mean():>+9.4f} {t_stat:>7.2f} {t_p:>8.4f}")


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
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        print(f"{k[0]:>10} {k[1]:>10} {k[2]:>6} {len(v):>3} "
              f"{v.mean():>9.4f} {sd:>8.4f} {e.mean():>9.3f}")


def lr_stability(recs):
    """Diverged runs and best loss per learning rate, with the default rate from the main grid"""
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
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="folder of run records, e.g. results/char")
    ap.add_argument("--metric", choices=["raw", "smoothed"], default="raw",
                    help="raw best validation loss, or minimum of the moving median")
    ap.add_argument("--window", type=int, default=11, help="evaluations in the moving median")
    args = ap.parse_args()
    recs = load(args.run_dir, args.metric, args.window)

    if not recs:
        raise SystemExit(f"no JSON records found in {args.run_dir}")

    print(f"metric: {args.metric}")
    summary_table(recs)
    analyze(recs)
    family_gap(recs)
    lr_stability(recs)
    downstream_table(recs)
