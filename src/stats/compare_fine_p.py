import os, glob, json, math
import numpy as np
from collections import defaultdict
from scipy import stats

def main():
    by_config = defaultdict(dict)

    for fp in glob.glob("runs/*.json"):
        try:
            with open(fp) as f:
                r = json.load(f)
        except Exception:
            continue

        if r.get("diverged", False) or r.get("lr_override", False):
            continue

        arch = r.get("arch", r.get("model", ""))
        mode = r.get("mode", "")
        p = r.get("p", None)
        if p is None:
            continue
        p = round(p, 3)
        fold = r.get("fold")
        seed = r.get("seed")

        if arch in ("nanogpt", "mingpt") and mode in ("qk", "std"):
            if p in (1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0):
                by_config[(arch, mode, p)][(fold, seed)] = r

    for arch in ["nanogpt", "mingpt"]:
        for mode in ["qk", "std"]:
            print(f"\n{'='*75}")
            print(f"   ARCH: {arch.upper()} | MODE: {mode.upper()}  (fine-grid analysis around p=2)")
            print(f"{'='*75}")
            print(f"{'p':>6} | {'n':>3} | {'Mean Loss':>9} | {'Std':>7} | {'Improv vs p=2':>13} | {'t-test p':>9} | {'Entropy':>8}")
            print(f"{'-'*75}")

            base_runs = by_config.get((arch, mode, 2.0), {})

            for p in [1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]:
                runs = by_config.get((arch, mode, p), {})
                n = len(runs)
                if n == 0:
                    print(f"{p:>6.2f} | {'0':>3} | {'(pending)':>9} |")
                    continue

                losses = [r["best_val_loss"] for r in runs.values()]
                mean_l = np.mean(losses)
                std_l = np.std(losses, ddof=1) if n > 1 else 0.0

                ents = [r["attn_entropy"] for r in runs.values() if math.isfinite(r.get("attn_entropy", float("nan")))]
                mean_ent = np.mean(ents) if ents else float("nan")

                if p == 2.0:
                    diff_str = "   BASELINE  "
                    pval_str = "    ---    "
                else:
                    common = set(runs.keys()) & set(base_runs.keys())
                    if len(common) >= 5:
                        # A positive improvement means a lower loss than p=2
                        diffs = [base_runs[k]["best_val_loss"] - runs[k]["best_val_loss"] for k in common]
                        mean_diff = np.mean(diffs)
                        sign = "+" if mean_diff > 0 else ""
                        diff_str = f"{sign}{mean_diff:>12.4f}"
                        t_res = stats.ttest_rel([base_runs[k]["best_val_loss"] for k in common],
                                                [runs[k]["best_val_loss"] for k in common])
                        pval_str = f"{t_res.pvalue:>9.4f}"
                    else:
                        diff_str = "        N/A  "
                        pval_str = "      N/A  "

                ent_str = f"{mean_ent:>8.3f}" if math.isfinite(mean_ent) else "     N/A"
                print(f"{p:>6.2f} | {n:>3} | {mean_l:>9.4f} | {std_l:>7.4f} | {diff_str} | {pval_str} | {ent_str}")

if __name__ == "__main__":
    main()
