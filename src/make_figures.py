# Publication figure generation from experiment run records

"""
Reads the records produced by train_char.py (char_level) and train_gpt2.py
(gpt2_small / gpt2_medium) and writes, one PDF per file:

  fig_bestval_<arch>.pdf        best val loss by p, per family
  fig_curves_<arch>_<mode>.pdf  mean validation trajectories per p
  fig_metrics_<arch>.pdf        entropy / logit gap / grad norm vs p
  fig_lr_stability.pdf          best loss and divergence fraction vs LR
  fig_scale_trend.pdf           best-p improvement over p=2 across scales

  python src/make_figures.py runs/ figures/
"""

import argparse, glob, json, math, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(run_dir):
    recs = []
    for fp in glob.glob(os.path.join(run_dir, "*.json")):
        with open(fp) as f:
            recs.append(json.load(f))

    # Same normalization as stats_analysis.py: model -> arch, 1e9 -> inf
    for r in recs:
        if "arch" not in r and "model" in r:
            r["arch"] = r["model"]
        if r["p"] >= 1e6:
            r["p"] = float("inf")
    return recs


def plabel(p):
    # p values sit on a categorical axis, 
    # with the max metric after the largest finite value
    return r"$\infty$" if math.isinf(p) else f"{p:g}"


def sort_ps(ps):
    return sorted(ps)


def xpos(p, ps_sorted):
    return ps_sorted.index(p)


def agg_best(recs):
    """(arch, mode, p) -> list of best finite val losses, main grid only"""
    d = defaultdict(list)
    for r in recs:
        if r["diverged"] or r.get("lr_override", False):
            continue
        if r["mode"] not in ("qk", "std"):
            continue
        d[(r["arch"], r["mode"], r["p"])].append(r["best_val_loss"])
    return d


def fig_bestval(recs, out_dir):
    # One line per family, with RMSNorm-QK as a flat reference line
    d = agg_best(recs)
    for arch in sorted({k[0] for k in d}):
        fig, ax = plt.subplots(figsize=(5, 3.2))
        
        for mode, style in [("qk", "o-"), ("std", "s--")]:
            ks = sorted({k[2] for k in d if k[0] == arch and k[1] == mode})
            if not ks:
                continue
            m = [np.mean(d[(arch, mode, p)]) for p in ks]
            s = [np.std(dd, ddof=1) if len(dd) > 1 else 0.0 for dd in
                 (d[(arch, mode, p)] for p in ks)]
            xs = [xpos(p, sort_ps(ks)) for p in ks]
            ax.errorbar(xs, m, yerr=s, fmt=style, capsize=3,
                        label="QK norm" if mode == "qk" else "standard")
            for x, p, v in zip(xs, ks, m):
                ax.annotate(plabel(p), (x, v), textcoords="offset points",
                            xytext=(0, 6), ha="center", fontsize=6)
                
        rms = [r for r in recs if r["arch"] == arch and r["mode"] == "rmsnorm_qk"
               and not r["diverged"] and not r.get("lr_override", False)]
        
        if rms:
            ax.axhline(np.mean([r["best_val_loss"] for r in rms]),
                       color="gray", ls=":", label="RMSNorm-QK")
            
        ks = sorted({k[2] for k in d if k[0] == arch})
        ax.set_xticks(range(len(sort_ps(ks))))
        ax.set_xticklabels([plabel(p) for p in sort_ps(ks)])
        ax.set_xlabel("$p$")
        ax.set_ylabel("best val loss")
        ax.set_title(arch)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fp = os.path.join(out_dir, f"fig_bestval_{arch}.pdf")
        fig.savefig(fp)
        plt.close(fig)
        print("wrote", fp)


def fig_curves(recs, out_dir):
    curves = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["diverged"] or r.get("lr_override", False):
            continue
        if r["mode"] not in ("qk", "std"):
            continue
        curves[(r["arch"], r["mode"])][r["p"]].append(r["val_history"])

    for (arch, mode), byp in curves.items():
        fig, ax = plt.subplots(figsize=(5, 3.2))
        plotted = 0
        for p in sort_ps(byp):
            hists = byp[p]

            # Histories share the eval grid within a config, so skip any set
            # that does not align
            iters = [h["iter"] for h in hists[0]]
            if not iters or not all([h["iter"] for h in hh] == iters for hh in hists):
                continue
            mean = np.mean([[h["val_loss"] for h in hh] for hh in hists], axis=0)
            ax.plot(iters, mean, label=plabel(p))
            plotted += 1

        if not plotted:
            plt.close(fig)
            continue

        ax.set_xlabel("iteration")
        ax.set_ylabel("val loss")
        ax.set_title(f"{arch} / {mode}")
        ax.legend(fontsize=6, title="$p$", title_fontsize=7)
        fig.tight_layout()
        fp = os.path.join(out_dir, f"fig_curves_{arch}_{mode}.pdf")
        fig.savefig(fp)
        plt.close(fig)
        print("wrote", fp)


def fig_metrics(recs, out_dir):
    # Three measured metrics against p, one panel each, both families overlaid
    metrics = defaultdict(lambda: defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))))
    
    for r in recs:
        if r["diverged"] or r.get("lr_override", False):
            continue
        if r["mode"] not in ("qk", "std"):
            continue
        for key in ("attn_entropy", "attn_logit_gap", "grad_norm_mean"):
            v = r.get(key, float("nan"))
            if math.isfinite(v):
                metrics[r["arch"]][r["mode"]][key][r["p"]].append(v)

    for arch, bymode in metrics.items():
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
        names = {"attn_entropy": "attention entropy (nats)",
                 "attn_logit_gap": "attention logit gap",
                 "grad_norm_mean": "grad norm before clipping"}
        
        for ax, key in zip(axes, ("attn_entropy", "attn_logit_gap", "grad_norm_mean")):
            all_ps = sorted({p for mode in bymode for p in bymode[mode][key]})
            for mode, style in [("qk", "o-"), ("std", "s--")]:
                byp = bymode[mode][key]
                ps = sort_ps(list(byp))
                if not ps:
                    continue
                vals = [np.mean(byp[p]) for p in ps]
                ax.plot([xpos(p, all_ps) for p in ps], vals, style,
                        label="QK norm" if mode == "qk" else "standard")
            ax.set_xticks(range(len(all_ps)))
            ax.set_xticklabels([plabel(p) for p in all_ps])
            ax.set_xlabel("$p$")
            ax.set_ylabel(names[key])

        axes[0].legend(fontsize=7)
        fig.suptitle(arch)
        fig.tight_layout()
        fp = os.path.join(out_dir, f"fig_metrics_{arch}.pdf")
        fig.savefig(fp)
        plt.close(fig)
        print("wrote", fp)


def fig_lr_stability(recs, out_dir):
    # Loss and divergence fraction against the learning rate, log scale
    agg = defaultdict(lambda: {"best": [], "div": 0, "n": 0})

    for r in recs:
        if r["arch"] != "nanogpt" or r["mode"] not in ("qk", "std"):
            continue
        if not (r.get("lr_override") or r["p"] in (2, 4)):
            continue
        k = (r["mode"], r["p"], float(r["lr"]))
        a = agg[k]
        a["n"] += 1
        if r["diverged"]:
            a["div"] += 1
        elif math.isfinite(r["best_val_loss"]):
            a["best"].append(r["best_val_loss"])
            
    if not agg:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2))
    series = [("qk", 2.0, "o-"), ("std", 2.0, "s--"),
              ("qk", 4.0, "^-"), ("std", 4.0, "v--")]
    
    for mode, p, style in series:
        ks = sorted([k for k in agg if k[0] == mode and k[1] == p], key=lambda k: k[2])
        if not ks:
            continue
        lrs = [k[2] for k in ks]
        best = [np.mean(agg[k]["best"]) if agg[k]["best"] else np.nan for k in ks]
        frac = [agg[k]["div"] / agg[k]["n"] for k in ks]
        lbl = f"{'QK' if mode == 'qk' else 'std'} p={p:g}"
        ax1.plot(lrs, best, style, label=lbl)
        ax2.plot(lrs, frac, style, label=lbl)

    ax1.set_xscale("log")
    ax1.set_xlabel("learning rate")
    ax1.set_ylabel("best val loss")
    ax2.set_xscale("log")
    ax2.set_xlabel("learning rate")
    ax2.set_ylabel("fraction diverged")
    ax1.legend(fontsize=7)
    fig.tight_layout()
    fp = os.path.join(out_dir, "fig_lr_stability.pdf")
    fig.savefig(fp)
    plt.close(fig)
    print("wrote", fp)


def fig_scale_trend(recs, out_dir):
    """
    Improvement of the best p over p=2, per family and scale

    Differences are taken within each corpus and scale, so char-level and BPE
    campaigns can share one axis without comparing losses across tokenizers.
    """
    per_scale = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["diverged"] or r.get("lr_override", False):
            continue
        if r["mode"] not in ("qk", "std"):
            continue
        if r.get("script") == "train_gpt2":
            scale = r.get("model", "gpt2-small")
        else:
            scale = r["arch"]
        per_scale[(scale, r["mode"])][r["p"]].append(r["best_val_loss"])
    if not per_scale:
        return

    scales = [s for s in ["mingpt", "nanogpt", "gpt2-small", "gpt2-medium"]
              if any(k[0] == s for k in per_scale)]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    width = 0.35

    for i, (mode, lbl) in enumerate([("qk", "QK norm"), ("std", "standard")]):
        deltas = []
        for s in scales:
            byp = per_scale[(s, mode)]
            if 2.0 not in byp or not byp[2.0]:
                deltas.append(np.nan)
                continue
            m2 = np.mean(byp[2.0])
            best = min(np.mean(v) for v in byp.values() if v)
            deltas.append(m2 - best)
        xs = np.arange(len(scales)) + (i - 0.5) * width
        ax.bar(xs, deltas, width=width, label=lbl)

    ax.set_xticks(range(len(scales)))
    ax.set_xticklabels(scales)
    ax.set_ylabel(r"$L^\star(p{=}2) - L^\star(p^{\ast})$")
    ax.set_title("best-p improvement over $p=2$, by scale")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fp = os.path.join(out_dir, "fig_scale_trend.pdf")
    fig.savefig(fp)
    plt.close(fig)
    print("wrote", fp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    recs = load(args.run_dir)
    if not recs:
        raise SystemExit(f"no JSON records found in {args.run_dir}")

    # Each builder writes its own PDFs, so one failing dataset should not
    # take down the rest of the report
    for builder in (fig_bestval, fig_curves, fig_metrics,
                    fig_lr_stability, fig_scale_trend):
        try:
            builder(recs, args.out_dir)
        except Exception as e:
            print(f"[warn] {builder.__name__} failed: {e}")
