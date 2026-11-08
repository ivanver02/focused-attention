# Publication figure generation from experiment run records

"""
Reads the records produced by train_char.py (char_level) and train_gpt2.py
(gpt2_small / gpt2_medium) and writes, both PDF and PNG per figure:

  fig_bestval_<arch>            best val loss by p, per family with baselines
  fig_fine_zoom_<arch>          high-density zoom on p in [1.5, 3.0] with basin minimum
  fig_curves_<arch>_<mode>      mean validation trajectories per p
  fig_metrics_<arch>            entropy / logit gap / grad norm vs p
  fig_lr_stability              best loss and divergence fraction vs LR
  fig_scale_trend               best-p improvement over p=2 across scales

Usage:
  python -m src.figures.make_figures runs/ figures/
  (run_dir may be a comma-separated list of directories, e.g. a,b)
"""

import argparse, glob, json, math, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba


def load(run_dir):
    """Read run records from a directory or a comma-separated list of them.

    If the same run appears in more than one directory only the first one is
    kept, so the caller controls precedence by ordering the directories.
    """
    recs, seen = [], set()
    for d in str(run_dir).split(","):
        for fp in sorted(glob.glob(os.path.join(d, "*.json"))):
            with open(fp) as f:
                r = json.load(f)

            # Same normalization as stats_analysis.py: model -> arch, 1e9 -> inf
            if "arch" not in r and "model" in r:
                r["arch"] = r["model"]
            if r["p"] >= 1e6:
                r["p"] = float("inf")

            key = (r["arch"], r["mode"], r["p"], r.get("fold"), r.get("seed"),
                   r.get("lr"))
            if key in seen:
                continue
            seen.add(key)
            recs.append(r)
    return recs


def plabel(p):
    return r"$\infty$" if math.isinf(p) else f"{p:g}"


def sort_ps(ps):
    return sorted(ps)


def xpos(p, ps_sorted):
    return ps_sorted.index(p)


def save_both(fig, out_dir, basename):
    for ext in (".pdf", ".png"):
        fp = os.path.join(out_dir, f"{basename}{ext}")
        fig.savefig(fp, dpi=200, bbox_inches="tight")
    print(f"wrote {basename}.pdf and {basename}.png")


ARCH_LABEL = {
    "mingpt": "minGPT, character level",
    "nanogpt": "nanoGPT, character level",
    "gpt2-small": "GPT-2 small",
    "gpt2-medium": "GPT-2 medium",
}


def budget_label(recs):
    """Human label for the training budget of a group of records, empty for
    the character-level runs, which are not measured in tokens."""
    toks = {r.get("total_tokens") for r in recs if r.get("total_tokens")}
    if not toks:
        return ""
    t = max(toks)
    for unit, scale in (("B", 1e9), ("M", 1e6)):
        v = t / scale
        if v >= 1:
            return f"{v:.3g}{unit} tokens"
    return f"{t / 1e3:.3g}k tokens"


def title_for(arch, recs, what=""):
    label = ARCH_LABEL.get(arch, arch)
    budget = budget_label(recs)
    head = f"{label}, {budget}" if budget else label
    return f"{head}: {what}" if what else head


def _rolling_median(y, window=11):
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


def metric_of(r, metric="raw", window=11):
    """Loss of a record under the raw or the smoothed metric.

    raw is the best validation checkpoint, smoothed is the minimum of a moving
    median of the validation curve, which ignores single-point spikes.
    """
    if metric == "raw":
        return r.get("best_val_loss")
    vh = r.get("val_history") or []
    if not vh:
        return None
    return float(_rolling_median([h["val_loss"] for h in vh], window).min())


def agg_best(recs, metric="raw"):
    """(arch, mode, p) -> list of best finite val losses"""
    d = defaultdict(list)
    for r in recs:
        if r["diverged"] or r.get("lr_override", False):
            continue
        if r["mode"] not in ("qk", "std", "rmsnorm_qk"):
            continue
        v = metric_of(r, metric)
        if v is None or not math.isfinite(v):
            continue
        d[(r["arch"], r["mode"], r["p"])].append(v)
    return d


def _style_axis(ax, xrot=0):
    ax.grid(axis="y", color="#d6d6d6", linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10)
    if xrot:
        for t in ax.get_xticklabels():
            t.set_rotation(xrot)
            t.set_ha("right")


def _band(ax, xs, mean, err, color):
    """Mean +/- one standard error as a light band instead of error bars.

    The fill carries a slightly darker edge so a band that is only a couple of
    pixels tall (the GPT-2 standard-scaling SEM is ~0.002) still reads as a
    shaded region rather than vanishing behind the mean line.
    """
    ax.fill_between(xs, mean - err, mean + err, facecolor=to_rgba(color, 0.22),
                    edgecolor=to_rgba(color, 0.55), linewidth=0.8, zorder=1)


def _note(ax, x, y, text, dx, dy, color):
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy),
                ha="center", fontsize=8.5, color=color, zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none",
                          alpha=0.85))


def fig_bestval(recs, out_dir, drop_outliers=0.25, metric="raw"):
    """One point per (mode, p).

    metric: "raw" takes the best validation checkpoint, "smoothed" the minimum
    of a moving median of the validation curve.

    drop_outliers: a point whose mean sits more than this above the median of
    all the means stays out of the axes and is reported in the legend instead.
    std at p=inf at the medium scale explodes and would flatten everything else.
    A reference method is drawn as a flat line only when it falls inside the
    range of the two families, otherwise its value goes to the legend.
    """
    d = agg_best(recs, metric)
    for arch in sorted({k[0] for k in d}):
        all_ks = sorted({k[2] for k in d if k[0] == arch})
        if not all_ks:
            continue
        cutoff = None
        if drop_outliers is not None:
            cutoff = np.median([np.mean(v) for k, v in d.items() if k[0] == arch])
            cutoff += drop_outliers

        plt.rcParams.update({"font.size": 11})
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        off = []
        
        for mode, marker, ls, col, label in [
                ("qk", "o", "-", "#1f77b4", "QK norm (focused)"),
                ("std", "s", "--", "#e07b39", r"Standard scaling ($d_k^{-1/p}$)")]:
            ks = sorted({k[2] for k in d if k[0] == arch and k[1] == mode})
            if not ks:
                continue
            vals = [d[(arch, mode, p)] for p in ks]
            m = np.array([np.mean(v) for v in vals])
            se = np.array([np.std(v, ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0
                           for v in vals])
            xs = np.array([xpos(p, all_ks) for p in ks], dtype=float)
            if cutoff is not None:
                keep = m <= cutoff
                off += [(f"{mode} p={plabel(ks[i])}", m[i]) for i in np.where(~keep)[0]]
                ks = [k for i, k in enumerate(ks) if keep[i]]
                m, se, xs = m[keep], se[keep], xs[keep]
                if not len(ks):
                    continue
            _band(ax, xs, m, se, col)
            ax.plot(xs, m, marker=marker, linestyle=ls, color=col, linewidth=1.7,
                    markersize=5.5, markeredgecolor="white", markeredgewidth=0.8,
                    label=label, zorder=3)

        fam_lo, fam_hi = ax.get_ylim()

        # Baselines go in as flat reference lines at p=2: they are not an lp
        # family, so there is no p to sweep. IKA p=2 is the kernel of Song et
        # al.; older-IKA records are skipped so they cannot corrupt the mean.
        # RMSNorm-QK is defined at p=2 only. A reference outside the range of
        # the families is not drawn, its value goes to the legend instead.
        ika_v = max((r.get("ika_version", 1) for r in recs if r["mode"] == "ika"),
                    default=None)
        for mode, color, ls, label in [
                ("ika", "#9467bd", ":", "IKA (Song et al., baseline)"),
                ("rmsnorm_qk", "#555555", "-.", "RMSNorm-QK (reference)")]:
            ref = [metric_of(r, metric) for r in recs
                   if r["arch"] == arch and r["mode"] == mode and not r["diverged"]
                   and r["p"] == 2.0
                   and (mode != "ika" or r.get("ika_version", 1) == ika_v)]
            ref = [v for v in ref if v is not None and math.isfinite(v)]
            if not ref:
                continue
            m = float(np.mean(ref))
            if fam_lo <= m <= fam_hi:
                ax.axhline(m, color=color, linestyle=ls, linewidth=1.4, zorder=2,
                           label=label)
                _note(ax, len(all_ks) - 1, m, f"{m:.4f}", -16, 5, color)
            else:
                off.append((label, m))

        # Only the points that carry the story are annotated
        for mode, p, col, dy in (("qk", 1.0, "#1f77b4", 9),
                                 ("qk", 2.25, "#1f77b4", 9),
                                 ("std", 2.0, "#b35c1e", -17),
                                 ("std", float("inf"), "#b35c1e", -17)):
            if (arch, mode, p) in d:
                _note(ax, xpos(p, all_ks), np.mean(d[(arch, mode, p)]),
                      f"{np.mean(d[(arch, mode, p)]):.4f}", 0, dy, col)
                
        ax.set_xticks(range(len(all_ks)))
        ax.set_xticklabels([plabel(p) for p in all_ks])
        _style_axis(ax, xrot=30 if len(all_ks) > 8 else 0)
        ax.set_xlabel("Norm exponent $p$")
        ax.set_ylabel("Smoothed best val loss" if metric == "smoothed"
                      else "Best validation loss")
        what = ("smoothed best validation loss against $p$" if metric == "smoothed"
                else "best validation loss against $p$")
        ax.set_title(title_for(arch, [r for r in recs if r["arch"] == arch], what),
                     fontsize=12)
        handles, _ = ax.get_legend_handles_labels()
        for lab, val in off:
            handles.append(plt.Line2D([], [], linestyle="none", color="none",
                                      label=f"{lab}: {val:.4f}, off scale"))
        ax.legend(handles=handles, fontsize=9, loc="upper center",
                  bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False,
                  title=r"Shaded: $\pm$1 SEM across runs", title_fontsize=8.5)
        fig.tight_layout()
        save_both(fig, out_dir, f"fig_bestval_{arch}")
        plt.close(fig)


def fig_references(recs, out_dir):
    """Reference methods (RMSNorm, IKA) next to the best qk, per arch."""
    picks = [("qk", 3.0, "QK norm\n(p=3)", "#1f77b4"),
             ("rmsnorm_qk", 2.0, "RMSNorm-QK\n(reference)", "#555555"),
             ("ika", 2.0, "IKA\n(p=2)", "#9467bd"),
             ("ika", 4.0, "IKA\n(p=4)", "#b58bd6")]
    for arch in sorted({r["arch"] for r in recs}):
        labels, means, errs, cols = [], [], [], []
        for mode, p, lab, col in picks:
            vals = [r["best_val_loss"] for r in recs
                    if r["arch"] == arch and r["mode"] == mode and r["p"] == p
                    and not r["diverged"] and not r.get("lr_override", False)
                    and math.isfinite(r["best_val_loss"])]
            if not vals:
                continue
            labels.append(lab)
            means.append(float(np.mean(vals)))
            errs.append(float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
                        if len(vals) > 1 else 0.0)
            cols.append(col)
        if not labels:
            continue

        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        xs = np.arange(len(labels))
        ax.bar(xs, means, yerr=errs, capsize=4, color=cols, alpha=0.9,
               edgecolor="white", width=0.62)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=9)
        _style_axis(ax)
        ax.set_ylabel("Best validation loss")
        ax.set_title(f"Reference methods ({arch})", fontsize=12)
        ax.set_ylim(min(means) - 0.008, max(means) + 0.02)
        for x, m in zip(xs, means):
            ax.annotate(f"{m:.4f}", (x, m), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=9)
        fig.tight_layout()
        save_both(fig, out_dir, f"fig_references_{arch}")
        plt.close(fig)


def fig_fine_zoom(recs, out_dir):
    """Dedicated high-density plot for the fine grid around p=2: p in [1.5, 3.0]"""
    d = agg_best(recs)
    for arch in sorted({k[0] for k in d}):
        fine_ps = sorted({k[2] for k in d if k[0] == arch and 1.5 <= k[2] <= 3.0})
        if len(fine_ps) < 3:
            continue

        plt.rcParams.update({"font.size": 11})
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        
        for mode, marker, ls, col, label in [
                ("qk", "o", "-", "#1f77b4", "QK norm (focused)"),
                ("std", "s", "--", "#e07b39", r"Standard scaling ($d_k^{-1/p}$)")]:
            ks = sorted({k[2] for k in d if k[0] == arch and k[1] == mode and 1.5 <= k[2] <= 3.0})
            if not ks:
                continue
            vals = [d[(arch, mode, p)] for p in ks]
            m = np.array([np.mean(v) for v in vals])
            se = np.array([np.std(v, ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0
                           for v in vals])
            _band(ax, np.array(ks, dtype=float), m, se, col)
            ax.plot(ks, m, marker=marker, linestyle=ls, color=col, linewidth=1.7,
                    markersize=5.5, markeredgecolor="white", markeredgewidth=0.8,
                    label=label, zorder=3)

        # Faint reference at the Euclidean QK baseline
        if (arch, "qk", 2.0) in d:
            ax.axhline(np.mean(d[(arch, "qk", 2.0)]), color="#1f77b4", ls=":",
                       linewidth=1.0, alpha=0.55, zorder=1)
        
        # Empirical minimum of QK norm and a corner box with the key numbers
        qk_fine = [(p, np.mean(d[(arch, "qk", p)])) for p in fine_ps if (arch, "qk", p) in d]
        box = []
        if qk_fine:
            min_p, min_loss = min(qk_fine, key=lambda x: x[1])
            ax.plot(min_p, min_loss, marker="*", markersize=15, color="crimson",
                    markeredgecolor="white", markeredgewidth=0.8, zorder=5,
                    label="QK minimum")
            box.append(f"QK min:   p={min_p:g}   {min_loss:.4f}")
        if (arch, "qk", 2.0) in d:
            box.append(f"QK p=2:            {np.mean(d[(arch, 'qk', 2.0)]):.4f}")
        if box:
            ax.text(0.025, 0.03, "\n".join(box), transform=ax.transAxes,
                    fontsize=9, va="bottom", ha="left", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.35", fc="white",
                              ec="#cccccc", alpha=0.95))

        ax.set_xticks(fine_ps)
        ax.set_xticklabels([f"{p:g}" for p in fine_ps])
        _style_axis(ax)
        ax.set_xlabel("Norm exponent $p$ (fine grid)")
        ax.set_ylabel("Best validation loss")
        ax.set_title(rf"Fine-grid zoom $p \in [1.5, 3.0]$ ({arch})", fontsize=12)
        ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.26),
                  ncol=3, frameon=False, title=r"Shaded: $\pm$1 SEM across runs",
                  title_fontsize=8.5)
        fig.tight_layout()
        save_both(fig, out_dir, f"fig_fine_zoom_{arch}")
        plt.close(fig)


def fig_curves(recs, out_dir):
    curves = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["diverged"] or r.get("lr_override", False):
            continue
        if r["mode"] not in ("qk", "std"):
            continue
        curves[(r["arch"], r["mode"])][r["p"]].append(r["val_history"])

    for (arch, mode), byp in curves.items():
        all_ps = sort_ps(byp)
        if not all_ps:
            continue

        # 1. Full curves
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        plotted = 0
        for p in all_ps:
            hists = byp[p]
            key = "iter" if "iter" in hists[0][0] else "step"
            iters = [h[key] for h in hists[0]]
            if not iters or not all([h[key] for h in hh] == iters for hh in hists):
                continue
            mean = np.mean([[h["val_loss"] for h in hh] for hh in hists], axis=0)
            ax.plot(iters, mean, label=plabel(p), alpha=0.85)
            plotted += 1

        if plotted:
            ax.set_xlabel("Step" if arch.startswith("gpt2") else "Iteration")
            ax.set_ylabel("Validation loss")
            ax.set_title(f"Learning curves: {arch} / {mode}")
            ax.legend(fontsize=6, title="$p$", title_fontsize=7, loc="upper right")
            fig.tight_layout()
            save_both(fig, out_dir, f"fig_curves_{arch}_{mode}")
        plt.close(fig)

        # 2. Fine-grid curves zoom if fine grid exists (e.g. p in [1.75, 2.5] plus 4.0)
        selected_ps = [p for p in all_ps if p in (1.75, 2.0, 2.25, 2.5, 4.0)]
        if len(selected_ps) >= 3:
            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            for p in selected_ps:
                hists = byp[p]
                key = "iter" if "iter" in hists[0][0] else "step"
                iters = [h[key] for h in hists[0]]
                if not iters or not all([h[key] for h in hh] == iters for hh in hists):
                    continue
                mean = np.mean([[h["val_loss"] for h in hh] for hh in hists], axis=0)
                lw = 2.0 if p == 2.25 else 1.2
                ls = "-" if p == 2.25 else ("--" if p == 2.0 else ":")
                ax.plot(iters, mean, label=plabel(p), linewidth=lw, linestyle=ls)
            ax.set_xlabel("Step" if arch.startswith("gpt2") else "Iteration")
            ax.set_ylabel("Validation loss")
            ax.set_title(f"Fine-grid trajectories: {arch} / {mode}")
            ax.legend(fontsize=7, title="$p$", title_fontsize=7, loc="upper right")
            fig.tight_layout()
            save_both(fig, out_dir, f"fig_curves_fine_{arch}_{mode}")
            plt.close(fig)


def fig_curves_paper(recs, out_dir):
    ps = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    for arch in sorted({r["arch"] for r in recs}):
        for mode in ("qk", "std"):
            plt.rcParams.update({"font.size": 10})
            fig, ax = plt.subplots(figsize=(5.6, 4.0))
            plotted = 0
            for p in ps:
                hists = [r["val_history"] for r in recs
                         if r["arch"] == arch and r["mode"] == mode and r["p"] == p
                         and not r["diverged"] and not r.get("lr_override", False)]
                if not hists:
                    continue
                key = "iter" if "iter" in hists[0][0] else "step"
                iters = [h[key] for h in hists[0]]
                if not iters or not all([h[key] for h in hh] == iters for hh in hists):
                    continue
                mean = np.mean([[h["val_loss"] for h in hh] for hh in hists], axis=0)
                ax.plot(iters, mean, linewidth=1.6, label=f"attn_p={p:g}")
                plotted += 1
            if not plotted:
                plt.close(fig)
                continue
            ax.set_xlabel("Step" if arch.startswith("gpt2") else "Iteration")
            ax.set_ylabel("Validation Loss")
            ax.set_title("Mean Validation Loss vs Iteration (averaged over folds)",
                         fontsize=11)
            ax.grid(True, linewidth=0.6, alpha=0.4)
            ax.legend(fontsize=8)
            fig.text(0.5, -0.03,
                     r"Figure 1: Per-$p$ validation loss curves, averaged by fold.",
                     ha="center", va="top", fontsize=9)
            fig.tight_layout()
            save_both(fig, out_dir, f"fig_curves_paper_{arch}_{mode}")
            plt.close(fig)


def fig_curves_selected(recs, out_dir):
    """Two-panel mean validation curves for a selected set of p (nanoGPT)."""
    selected = [2.0, 2.5, 3.0, 4.0, 6.0, 8.0, float("inf")]
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)
    colors = plt.cm.viridis(np.linspace(0.0, 1.0, len(selected)))
    for ax, mode, subtitle in ((axes[0], "qk", "QK norm (focused)"),
                               (axes[1], "std", r"Standard scaling ($d_k^{-1/p}$)")):
        for p, col in zip(selected, colors):
            hists = [r["val_history"] for r in recs
                     if r["arch"] == "nanogpt" and r["mode"] == mode and r["p"] == p
                     and not r["diverged"] and not r.get("lr_override", False)]
            if not hists:
                continue
            key = "iter" if "iter" in hists[0][0] else "step"
            iters = [h[key] for h in hists[0]]
            if not iters or not all([h[key] for h in hh] == iters for hh in hists):
                continue
            mean = np.mean([[h["val_loss"] for h in hh] for hh in hists], axis=0)
            ax.plot(iters, mean, color=col, linewidth=1.6, label=f"p={plabel(p)}")
        ax.set_title(subtitle)
        ax.set_xlabel("Training steps")
        ax.grid(True, linewidth=0.6, alpha=0.4)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Validation loss")
    fig.suptitle("Validation curves by p (char, nanoGPT)")
    fig.tight_layout()
    save_both(fig, out_dir, "fig_curves_nanogpt_selected")
    plt.close(fig)


def fig_curves_zoom(recs, out_dir):
    """Four panels for a selected set of p, one row per family: the whole run on
    the left, and on the right a zoom on the region where most exponents attain
    their minimum, which is where their ordering is visible. The maximum-metric
    run is still descending there and reaches its own minimum later, which the
    left column shows."""
    selected = [1.5, 2.0, 2.5, 3.0, 4.0, 8.0, float("inf")]
    zoom = (1200, 2600, "minimum region")
    colors = plt.cm.viridis(np.linspace(0.0, 1.0, len(selected)))
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.4))
    for row, (mode, name) in enumerate((("qk", "Query--key normalization"),
                                        ("std", "Standard scaling"))):
        curves = {}
        for p in selected:
            hists = [r["val_history"] for r in recs
                     if r["arch"] == "nanogpt" and r["mode"] == mode
                     and r["p"] == p and not r["diverged"]
                     and not r.get("lr_override", False)]
            if not hists:
                continue
            key = "iter" if "iter" in hists[0][0] else "step"
            iters = [h[key] for h in hists[0]]
            if not iters or not all([h[key] for h in hh] == iters for hh in hists):
                continue
            curves[p] = (np.asarray(iters),
                         np.mean([[h["val_loss"] for h in hh] for hh in hists],
                                 axis=0))
        for col_i, (lo, hi, tag) in enumerate(((None, None, "full training"), zoom)):
            ax = axes[row][col_i]
            for p, col in zip(selected, colors):
                if p not in curves:
                    continue
                x, y = curves[p]
                m = (np.ones_like(x, dtype=bool) if lo is None
                     else ((x >= lo) & (x <= hi)))
                ax.plot(x[m], y[m], color=col, linewidth=1.6,
                        label=f"$p$={plabel(p)}")
            ax.set_title(f"{name}, {tag}")
            ax.set_xlabel("Training steps")
            ax.set_ylabel("Validation loss")
            ax.grid(True, linewidth=0.6, alpha=0.4)
            ax.legend(fontsize=7)
    fig.suptitle("nanoGPT, character level: mean validation loss against training steps")
    fig.tight_layout()
    save_both(fig, out_dir, "fig_curves_nanogpt_zoom")
    plt.close(fig)


def fig_metrics(recs, out_dir):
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
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2))
        names = {"attn_entropy": "Attention entropy (nats)",
                 "attn_logit_gap": "Logit gap (top1 - top2)",
                 "grad_norm_mean": "Gradient norm (before clipping)"}
        
        for ax, key in zip(axes, ("attn_entropy", "attn_logit_gap", "grad_norm_mean")):
            all_ps = sorted({p for mode in bymode for p in bymode[mode][key]})
            if not all_ps:
                continue
            for mode, style, col in [("qk", "o-", "#1f77b4"), ("std", "s--", "#ff7f0e")]:
                byp = bymode[mode][key]
                ps = sort_ps(list(byp))
                if not ps:
                    continue
                vals = [np.mean(byp[p]) for p in ps]
                ax.plot([xpos(p, all_ps) for p in ps], vals, style, color=col,
                        label="QK norm" if mode == "qk" else "Standard")
            ax.set_xticks(range(len(all_ps)))
            ax.set_xticklabels([plabel(p) for p in all_ps], rotation=35 if len(all_ps) > 8 else 0)
            ax.set_xlabel("$p$")
            ax.set_ylabel(names[key])

        axes[0].legend(fontsize=7)
        fig.suptitle(f"Internal attention metrics ({arch})", y=1.02)
        fig.tight_layout()
        save_both(fig, out_dir, f"fig_metrics_{arch}")
        plt.close(fig)


def fig_metrics_split(recs, out_dir):
    """One file per internal quantity, for single-column figures."""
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

    names = {"attn_entropy": ("Attention entropy (nats)", "entropy"),
             "attn_logit_gap": ("Logit gap (top1 - top2)", "gap"),
             "grad_norm_mean": ("Gradient norm (before clipping)", "grad")}
    for arch, bymode in metrics.items():
        for key, (ylabel, short) in names.items():
            all_ps = sorted({p for mode in bymode for p in bymode[mode][key]})
            if not all_ps:
                continue
            fig, ax = plt.subplots(figsize=(5.9, 3.7))
            ax.set_title(title_for(arch, [r for r in recs if r["arch"] == arch]),
                         fontsize=11)
            for mode, style, col in [("qk", "o-", "#1f77b4"),
                                     ("std", "s--", "#ff7f0e")]:
                byp = bymode[mode][key]
                ps = sort_ps(list(byp))
                if not ps:
                    continue
                vals = [np.mean(byp[p]) for p in ps]
                ax.plot([xpos(p, all_ps) for p in ps], vals, style, color=col,
                        label="QK norm" if mode == "qk" else "Standard")
            ax.set_xticks(range(len(all_ps)))
            ax.set_xticklabels([plabel(p) for p in all_ps],
                               rotation=35 if len(all_ps) > 8 else 0)
            ax.set_xlabel("$p$")
            ax.set_ylabel(ylabel)
            ax.grid(True, linewidth=0.6, alpha=0.4)
            ax.legend(fontsize=8)
            fig.tight_layout()
            save_both(fig, out_dir, f"fig_metrics_{arch}_{short}")
            plt.close(fig)


def fig_dose(recs, out_dir):
    """Two-panel dose-response: validation loss and attention entropy vs p"""
    d = agg_best(recs)
    ent = defaultdict(list)
    for r in recs:
        if r["diverged"] or r.get("lr_override", False):
            continue
        if r["mode"] not in ("qk", "std"):
            continue
        v = r.get("attn_entropy", float("nan"))
        if math.isfinite(v):
            ent[(r["arch"], r["mode"], r["p"])].append(v)

    for arch in sorted({k[0] for k in d}):
        all_ks = sorted({k[2] for k in d if k[0] == arch})
        if len(all_ks) < 3:
            continue

        plt.rcParams.update({"font.size": 11})
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
        series = [("qk", "o", "-", "#1f77b4", "QK norm (focused)"),
                  ("std", "s", "--", "#e07b39", r"Standard scaling ($d_k^{-1/p}$)"),
                  ("rmsnorm_qk", "^", "-.", "#7f7f7f", "RMSNorm-QK (reference)")]

        for ax, (src, ylabel) in zip(axes, ((d, "Best validation loss"),
                                            (ent, "Attention entropy (nats)"))):
            for mode, marker, ls, col, label in series:
                ks = sorted({k[2] for k in src if k[0] == arch and k[1] == mode})
                if not ks:
                    continue
                xs = np.array([xpos(p, all_ks) for p in ks], dtype=float)
                m = np.array([np.mean(src[(arch, mode, p)]) for p in ks])
                se = np.array([np.std(src[(arch, mode, p)], ddof=1) /
                               math.sqrt(len(src[(arch, mode, p)]))
                               if len(src[(arch, mode, p)]) > 1 else 0.0 for p in ks])
                _band(ax, xs, m, se, col)
                ax.plot(xs, m, marker=marker, linestyle=ls, color=col,
                        linewidth=1.7, markersize=5.5, markeredgecolor="white",
                        markeredgewidth=0.8, label=label, zorder=3)
            ax.set_xticks(range(len(all_ks)))
            ax.set_xticklabels([plabel(p) for p in all_ks],
                               rotation=30 if len(all_ks) > 8 else 0)
            _style_axis(ax)
            ax.set_xlabel("Norm exponent $p$")
            ax.set_ylabel(ylabel)

        axes[0].legend(fontsize=9, loc="upper center",
                       bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False,
                       title=r"Shaded: $\pm$1 SEM across runs", title_fontsize=8.5)
        axes[0].set_title("Validation loss", fontsize=11)
        axes[1].set_title("Attention entropy", fontsize=11)
        fig.suptitle(f"Dose-response of the norm exponent ({arch})", y=1.02)
        fig.tight_layout()
        save_both(fig, out_dir, f"fig_dose_{arch}")
        plt.close(fig)


def fig_lr_stability(recs, out_dir):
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    series = [("qk", 2.0, "o-", "#1f77b4"), ("std", 2.0, "s--", "#ff7f0e"),
              ("qk", 4.0, "^-", "#2ca02c"), ("std", 4.0, "v--", "#d62728")]
    
    for mode, p, style, col in series:
        ks = sorted([k for k in agg if k[0] == mode and k[1] == p], key=lambda k: k[2])
        if not ks:
            continue
        lrs = [k[2] for k in ks]
        best = [np.mean(agg[k]["best"]) if agg[k]["best"] else np.nan for k in ks]
        frac = [agg[k]["div"] / agg[k]["n"] for k in ks]
        lbl = f"{'QK' if mode == 'qk' else 'std'} p={p:g}"
        ax1.plot(lrs, best, style, color=col, label=lbl)
        ax2.plot(lrs, frac, style, color=col, label=lbl)

    ax1.set_xscale("log")
    ax1.set_xlabel("Learning rate (LR)")
    ax1.set_ylabel("Best validation loss")
    ax1.set_title("Loss vs learning rate")
    ax1.legend(fontsize=7)

    ax2.set_xscale("log")
    ax2.set_xlabel("Learning rate (LR)")
    ax2.set_ylabel("Divergence fraction")
    ax2.set_title("Divergence fraction vs LR")
    ax2.legend(fontsize=7)

    fig.tight_layout()
    save_both(fig, out_dir, "fig_lr_stability")
    plt.close(fig)


def fig_scale_trend(recs, out_dir):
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
    if not scales:
        return

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    width = 0.35

    for i, (mode, lbl, col) in enumerate([("qk", "QK norm", "#1f77b4"), ("std", "Standard", "#ff7f0e")]):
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
        ax.bar(xs, deltas, width=width, label=lbl, color=col)

    ax.set_xticks(range(len(scales)))
    ax.set_xticklabels(scales)
    ax.set_ylabel(r"Improvement over $p=2$: $L^\star(2) - L^\star(p^{\ast})$")
    ax.set_title("Maximum improvement over $p=2$ by model scale")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_both(fig, out_dir, "fig_scale_trend")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    recs = load(args.run_dir)
    if not recs:
        raise SystemExit(f"no JSON records found in {args.run_dir}")

    for builder in (fig_bestval, fig_references, fig_fine_zoom, fig_curves,
                    fig_curves_paper, fig_curves_selected, fig_curves_zoom,
                    fig_metrics, fig_metrics_split, fig_dose,
                    fig_lr_stability, fig_scale_trend):
        try:
            builder(recs, args.out_dir)
        except Exception as e:
            print(f"[warn] {builder.__name__} failed: {e}")

