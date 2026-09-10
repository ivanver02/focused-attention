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


def agg_best(recs):
    """(arch, mode, p) -> list of best finite val losses"""
    d = defaultdict(list)
    for r in recs:
        if r["diverged"] or r.get("lr_override", False):
            continue
        if r["mode"] not in ("qk", "std"):
            continue
        d[(r["arch"], r["mode"], r["p"])].append(r["best_val_loss"])
    return d


def fig_bestval(recs, out_dir):
    d = agg_best(recs)
    for arch in sorted({k[0] for k in d}):
        all_ks = sorted({k[2] for k in d if k[0] == arch})
        if not all_ks:
            continue

        fig_w = 6.5 if len(all_ks) > 8 else 5.2
        fig, ax = plt.subplots(figsize=(fig_w, 3.5))
        
        for mode, style, col in [("qk", "o-", "#1f77b4"), ("std", "s--", "#ff7f0e")]:
            ks = sorted({k[2] for k in d if k[0] == arch and k[1] == mode})
            if not ks:
                continue
            m = [np.mean(d[(arch, mode, p)]) for p in ks]
            s = [np.std(d[(arch, mode, p)], ddof=1) if len(d[(arch, mode, p)]) > 1 else 0.0 for p in ks]
            xs = [xpos(p, all_ks) for p in ks]
            ax.errorbar(xs, m, yerr=s, fmt=style, color=col, capsize=3,
                        label="QK norm (Focused)" if mode == "qk" else "Standard ($d_k^{1/p}$)")
            for x, p, v in zip(xs, ks, m):
                # Annotate key points to keep graph readable
                if len(all_ks) <= 8 or p in (1.0, 2.0, 2.25, 4.0, 8.0, float("inf")):
                    ax.annotate(f"{v:.4f}", (x, v), textcoords="offset points",
                                xytext=(0, 6), ha="center", fontsize=6.5)
                
        rms = [r for r in recs if r["arch"] == arch and r["mode"] == "rmsnorm_qk"
               and not r["diverged"] and not r.get("lr_override", False)]
        if rms:
            rms_mean = np.mean([r["best_val_loss"] for r in rms])
            ax.axhline(rms_mean, color="#7f7f7f", ls=":", linewidth=1.2,
                       label=f"RMSNorm-QK ({rms_mean:.4f})")
            
        ika = [r for r in recs if r["arch"] == arch and r["mode"] == "ika"
               and not r["diverged"] and not r.get("lr_override", False)]
        if ika:
            ika_mean = np.mean([r["best_val_loss"] for r in ika])
            ax.axhline(ika_mean, color="#9467bd", ls="-.", linewidth=1.2,
                       label=f"IKA Song et al. ({ika_mean:.4f})")

        ax.set_xticks(range(len(all_ks)))
        ax.set_xticklabels([plabel(p) for p in all_ks], rotation=30 if len(all_ks) > 8 else 0)
        ax.set_xlabel("Exponente de norma $p$")
        ax.set_ylabel("Mejor Pérdida de Validación")
        ax.set_title(f"Mejor Pérdida de Validación vs $p$ ({arch})")
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        save_both(fig, out_dir, f"fig_bestval_{arch}")
        plt.close(fig)


def fig_fine_zoom(recs, out_dir):
    """Dedicated high-density plot for the fine grid around p=2: p in [1.5, 3.0]"""
    d = agg_best(recs)
    for arch in sorted({k[0] for k in d}):
        fine_ps = sorted({k[2] for k in d if k[0] == arch and 1.5 <= k[2] <= 3.0})
        if len(fine_ps) < 3:
            continue

        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        
        for mode, style, col in [("qk", "o-", "#1f77b4"), ("std", "s--", "#ff7f0e")]:
            ks = sorted({k[2] for k in d if k[0] == arch and k[1] == mode and 1.5 <= k[2] <= 3.0})
            if not ks:
                continue
            m = [np.mean(d[(arch, mode, p)]) for p in ks]
            s = [np.std(d[(arch, mode, p)], ddof=1) if len(d[(arch, mode, p)]) > 1 else 0.0 for p in ks]
            ax.errorbar(ks, m, yerr=s, fmt=style, color=col, capsize=3.5,
                        label="QK norm (Focused)" if mode == "qk" else "Standard ($d_k^{1/p}$)")
            for p, v in zip(ks, m):
                ax.annotate(f"{v:.4f}", (p, v), textcoords="offset points",
                            xytext=(0, 6), ha="center", fontsize=7)

        # Baseline horizontal reference at p=2.0 for QK norm
        if (arch, "qk", 2.0) in d:
            p2_val = np.mean(d[(arch, "qk", 2.0)])
            ax.axhline(p2_val, color="#1f77b4", ls=":", alpha=0.5,
                       label=f"Línea base QK $p=2.0$ ({p2_val:.4f})")
        
        # Highlight empirical minimum of QK norm
        qk_fine = [(p, np.mean(d[(arch, "qk", p)])) for p in fine_ps if (arch, "qk", p) in d]
        if qk_fine:
            min_p, min_loss = min(qk_fine, key=lambda x: x[1])
            ax.plot(min_p, min_loss, marker="*", markersize=13, color="crimson",
                    zorder=5, label=f"Mínimo QK: $p={min_p:g}$ ({min_loss:.4f})")

        ax.set_xticks(fine_ps)
        ax.set_xticklabels([f"{p:g}" for p in fine_ps])
        ax.set_xlabel("Exponente de norma $p$ (Rejilla Fina)")
        ax.set_ylabel("Mejor Pérdida de Validación")
        ax.set_title(f"Detalle Rejilla Fina $p \in [1.5, 3.0]$ ({arch})")
        ax.legend(fontsize=7, loc="best")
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
            iters = [h["iter"] for h in hists[0]]
            if not iters or not all([h["iter"] for h in hh] == iters for hh in hists):
                continue
            mean = np.mean([[h["val_loss"] for h in hh] for hh in hists], axis=0)
            ax.plot(iters, mean, label=plabel(p), alpha=0.85)
            plotted += 1

        if plotted:
            ax.set_xlabel("Iteración")
            ax.set_ylabel("Pérdida de Validación")
            ax.set_title(f"Curvas de Aprendizaje: {arch} / {mode}")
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
                iters = [h["iter"] for h in hists[0]]
                if not iters or not all([h["iter"] for h in hh] == iters for hh in hists):
                    continue
                mean = np.mean([[h["val_loss"] for h in hh] for hh in hists], axis=0)
                lw = 2.0 if p == 2.25 else 1.2
                ls = "-" if p == 2.25 else ("--" if p == 2.0 else ":")
                ax.plot(iters, mean, label=plabel(p), linewidth=lw, linestyle=ls)
            ax.set_xlabel("Iteración")
            ax.set_ylabel("Pérdida de Validación")
            ax.set_title(f"Trayectorias en Rejilla Fina: {arch} / {mode}")
            ax.legend(fontsize=7, title="$p$", title_fontsize=7, loc="upper right")
            fig.tight_layout()
            save_both(fig, out_dir, f"fig_curves_fine_{arch}_{mode}")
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
        names = {"attn_entropy": "Entropía de Atención (nats)",
                 "attn_logit_gap": "Logit Gap (max - mean)",
                 "grad_norm_mean": "Norma Gradiente (antes de clip)"}
        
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
        fig.suptitle(f"Métricas Internas de Atención ({arch})", y=1.02)
        fig.tight_layout()
        save_both(fig, out_dir, f"fig_metrics_{arch}")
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
    ax1.set_xlabel("Tasa de Aprendizaje (LR)")
    ax1.set_ylabel("Mejor Pérdida de Validación")
    ax1.set_title("Pérdida vs Tasa de Aprendizaje")
    ax1.legend(fontsize=7)

    ax2.set_xscale("log")
    ax2.set_xlabel("Tasa de Aprendizaje (LR)")
    ax2.set_ylabel("Fracción Divergida")
    ax2.set_title("Fracción de Divergencia vs LR")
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
    ax.set_ylabel(r"Mejora frente a $p=2$: $L^\star(2) - L^\star(p^{\ast})$")
    ax.set_title("Mejora Máxima sobre $p=2$ por Escala de Modelo")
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

    for builder in (fig_bestval, fig_fine_zoom, fig_curves, fig_metrics,
                    fig_lr_stability, fig_scale_trend):
        try:
            builder(recs, args.out_dir)
        except Exception as e:
            print(f"[warn] {builder.__name__} failed: {e}")

