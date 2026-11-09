# Largest attention logit along training for both families

"""
  python -m src.figures.plot_logits results/gpt2-small_logits figures/
"""

import argparse, glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TOKENS_PER_STEP = 131072
COLOR = {"qk": "tab:blue", "std": "tab:orange"}
STYLE = {2.0: "-", 8.0: "--", float("inf"): ":"}
FAMILY = {"qk": "Query-key normalization", "std": "Standard scaling"}


def plabel(p):
    return r"\infty" if np.isinf(p) else f"{p:g}"


def load(run_dir):
    """(mode, p) -> list of runs, each with tokens, largest logit and logit over bound"""
    runs = defaultdict(list)
    for fp in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        with open(fp) as f:
            r = json.load(f)
        p = float("inf") if r["p"] >= 1e6 else float(r["p"])
        vh = r["val_history"]

        # The largest logit over the layers at every validation
        run = dict(seed=r["seed"],
                   tokens=np.array([h["step"] * TOKENS_PER_STEP / 1e9 for h in vh]),
                   logit=np.array([max(h["max_logit"]) for h in vh]),
                   loss=np.array([h["val_loss"] for h in vh]))

        # In qk every layer has its bound, and the worst layer is the one closest to it
        if r["mode"] == "qk":
            run["ratio"] = np.array([max(l / b for l, b in zip(h["max_logit"], h["logit_bound"]))
                                     for h in vh])
            run["alpha"] = np.array([max(h["max_alpha"]) for h in vh])
        runs[(r["mode"], p)].append(run)
    return runs


def summary(runs):
    """Numbers quoted in the text"""
    for (mode, p), rs in sorted(runs.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        peaks = [r["logit"].max() for r in rs]
        ends = [r["logit"][-1] for r in rs]
        print(f"{mode} p={plabel(p)}: largest logit at the first validation "
              f"{min(r['logit'][0] for r in rs):.1f}-{max(r['logit'][0] for r in rs):.1f}, "
              f"at the end {min(ends):.1f}-{max(ends):.1f}, peak {min(peaks):.3g}-{max(peaks):.3g}")
        if mode == "qk":
            print(f"    logit over bound at most {max(r['ratio'].max() for r in rs):.2f}, "
                  f"gain {rs[0]['alpha'][0]:.2f} at the start and "
                  f"{min(r['alpha'][-1] for r in rs):.2f}-{max(r['alpha'][-1] for r in rs):.2f} at the end")


def band(ax, rs, key, color, style, label):
    """Median over seeds as a line and the range of the seeds as a light band"""
    n = min(len(r[key]) for r in rs)
    tokens = rs[0]["tokens"][:n]
    values = np.array([r[key][:n] for r in rs])
    ax.fill_between(tokens, values.min(0), values.max(0), color=color, alpha=0.15, lw=0)
    ax.plot(tokens, np.median(values, 0), color=color, ls=style, lw=1.6, label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    runs = load(args.run_dir)
    summary(runs)

    fig, (ax_logit, ax_ratio) = plt.subplots(1, 2, figsize=(11.0, 4.0))

    # Left, the largest logit of both families on a log scale
    for (mode, p), rs in sorted(runs.items(), key=lambda kv: (kv[0][0] != "std", kv[0][1])):
        band(ax_logit, rs, "logit", COLOR[mode], STYLE[p], f"{FAMILY[mode]}, $p={plabel(p)}$")
    ax_logit.set_yscale("log")
    ax_logit.set_xlabel("Training tokens (B)")
    ax_logit.set_ylabel("Largest attention logit")
    ax_logit.set_title("Largest logit along training")
    ax_logit.legend(fontsize=7.5, loc="upper left")
    ax_logit.grid(alpha=0.3)

    # Right, the normalized family against the bound of its gain
    for (mode, p), rs in sorted(runs.items(), key=lambda kv: kv[0][1]):
        if mode == "qk":
            band(ax_ratio, rs, "ratio", COLOR[mode], STYLE[p], f"$p={plabel(p)}$")
    ax_ratio.axhline(1.0, color="k", lw=0.9, ls="--", label="Bound")
    ax_ratio.set_ylim(0, 1.1)
    ax_ratio.set_xlabel("Training tokens (B)")
    ax_ratio.set_ylabel("Largest logit over its bound")
    ax_ratio.set_title("Query-key normalization against its bound")
    ax_ratio.legend(fontsize=7.5, loc="lower right")
    ax_ratio.grid(alpha=0.3)

    fig.tight_layout()
    for ext in (".pdf", ".png"):
        fig.savefig(os.path.join(args.out_dir, "fig_logits" + ext), dpi=200, bbox_inches="tight")
    print("wrote fig_logits.pdf and fig_logits.png")


if __name__ == "__main__":
    main()
