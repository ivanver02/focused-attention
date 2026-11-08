import argparse, glob, json, math, os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DIRS = {
    ("qk", 2.0): ["runs_gpt2_10B_EqualStart", "runs_gpt2_10B_A"],
    ("qk", 3.0): ["runs_gpt2_10B_InitA", "runs_gpt2_10B_stdp3"],
    ("qk", 4.0): ["runs_gpt2_10B_InitA"],
    ("qk", float("inf")): ["runs_gpt2_10B_A"],
    ("rmsnorm_qk", 2.0): ["runs_gpt2_10B_rmsnorm"],
    ("std", 2.0): ["runs_gpt2_10B_EqualStart", "runs_gpt2_10B_A"],
    ("std", 2.5): ["runs_gpt2_10B_stdp25"],
    ("std", 3.0): ["runs_gpt2_10B_stdp3"],
}
DIRS_MEDIUM = {
    ("qk", 2.0): ["runs_gpt2_10B_medium"],
    ("qk", 3.0): ["runs_gpt2_10B_medium"],
    ("qk", 4.0): ["runs_gpt2_10B_medium"],
    ("qk", 6.0): ["runs_gpt2_10B_medium"],
    ("qk", float("inf")): ["runs_gpt2_10B_medium"],
    ("rmsnorm_qk", 2.0): ["runs_gpt2_10B_medium"],
    ("std", 2.0): ["runs_gpt2_10B_medium"],
    ("std", 3.0): ["runs_gpt2_10B_medium"],
}
# Records of the separate 655M-token campaign, used as reference points in the
# gap figure. They are the runs behind the 655M table of the paper
DIRS_655M = {
    "gpt2-small": ["old_results/runs_gpt2_655M"],
    "gpt2-medium": ["runs_gpt2_655M_medium"],
}
# qk p2 / std p2: the seeds 0-2 live in *_EqualStart (valid, A == B at p=2) and
# the new seeds in runs_gpt2_10B_A. qk p3/p4 only from InitA: init matters for
# qk when p != 2.
# qk p3 10B lives in runs_gpt2_10B_pDose_EqualStart (B) / InitA (A) on the
# cluster; std p2 at 2e-4 in runs_gpt2_10B_lr2e4_EqualStart. Not in this copy.
OVERRIDE = {}
BASE = "std p2"
MODE_LABEL = {"qk": "QK norm (focused)", "std": r"Standard scaling ($d_k^{-1/p}$)",
              "rmsnorm_qk": "RMSNorm-QK (reference)"}
COLOR = {"qk": "tab:blue", "std": "tab:orange", "rmsnorm_qk": "tab:green"}
MARKER = {"qk": "o", "std": "s", "rmsnorm_qk": "^"}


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


def load_10b(dirs_map=None, metric="raw"):
    dirs_map = dirs_map or DIRS
    by_cfg = defaultdict(list)
    for (mode, p), dirs in dirs_map.items():
        dirs = OVERRIDE.get((mode, p), dirs)
        for d in dirs:
            for fp in glob.glob(os.path.join(d, "*.json")):
                try:
                    r = json.load(open(fp))
                except (OSError, ValueError):
                    continue
                rp = float(r.get("p", 0))
                if rp >= 1e6:
                    rp = float("inf")
                if r.get("mode") != mode or rp != p or r.get("diverged"):
                    continue
                vh = r.get("val_history") or []
                if metric == "raw":
                    v = r.get("best_val_loss")
                else:
                    v = (float(_rolling_median([h["val_loss"] for h in vh]).min())
                         if vh else None)
                if v is None:
                    continue
                tok = (vh[-1]["step"] * (r["total_tokens"] / r["max_steps"]) / 1e9) if vh else None
                by_cfg[(mode, p)].append((v, tok))
    return by_cfg


def fig_bestval(by_cfg, out_dir):
    qk_ps = sorted(p for (m, p) in by_cfg if m == "qk")
    std_ps = sorted(p for (m, p) in by_cfg if m == "std")
    xs = list(range(len(qk_ps) + len(std_ps)))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fig, ax = _panel(ax, by_cfg)
    save(fig, out_dir, "fig_bestval_gpt2-small_10B")


def fig_bestval_medium(out_dir, metric="raw"):
    by_cfg = load_10b(DIRS_MEDIUM, metric)
    print("10B medium configs loaded:", {k: len(v) for k, v in sorted(by_cfg.items())})
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    what = ("smoothed best validation loss" if metric == "smoothed"
            else "best validation loss")
    ylab = "Smoothed best val loss" if metric == "smoothed" else "Best val loss"
    _panel(ax, by_cfg, title=f"GPT-2 medium, 10B tokens: {what} against $p$",
           ylabel=ylab)
    save(fig, out_dir, "fig_bestval_gpt2-medium_10B")


def _panel(ax, by_cfg, title="GPT-2 small, 10B tokens: best validation loss against $p$",
           ylabel="Best val loss"):
    stats = {}
    for (mode, p), rows in by_cfg.items():
        vals = np.array([v for v, _ in rows])
        sem = vals.std(ddof=1) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        stats[(mode, p)] = (vals.mean(), sem, len(vals))
    # One equally spaced slot per exponent, shared by the two families, so the
    # same p is compared at the same position. Colour and marker tell them apart
    ks = sorted({p for (_, p) in stats})
    slot = {p: i for i, p in enumerate(ks)}

    for mode in ("std", "qk"):
        for p in sorted(p for (m, p) in stats if m == mode):
            mean, sem, _ = stats[(mode, p)]
            x = slot[p]
            ax.errorbar(x, mean, yerr=sem, marker=MARKER[mode], color=COLOR[mode],
                        markersize=7, capsize=3, label=None)
            ax.scatter([x], [mean], color=COLOR[mode], s=22, zorder=5)
    # reference at its own x-position is drawn as a horizontal band
    rmean, rsem, _ = stats[("rmsnorm_qk", 2.0)]
    ax.axhspan(rmean - rsem, rmean + rsem, color="tab:green", alpha=0.15, lw=0)
    ax.axhline(rmean, color="tab:green", ls="--", lw=1.2, alpha=0.9,
               label=MODE_LABEL["rmsnorm_qk"] + f" ({rmean:.4f})")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([_plabel(p) for p in ks])
    ax.set_xlim(-0.4, len(ks) - 0.6)
    handles = [plt.Line2D([], [], color=COLOR[m], marker=MARKER[m], ls="", markersize=7)
               for m in ("qk", "std")]
    handles.append(plt.Line2D([], [], color="tab:green", ls="--"))
    ax.legend(handles, [MODE_LABEL[m] for m in ("qk", "std")] + [MODE_LABEL["rmsnorm_qk"]],
              fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=3, frameon=False)
    ax.set_xlabel(r"Norm exponent $p$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    return stats


def draw_washout(ax, hist=None):
    """Delta of (p, p=2) per family across the token budget: best-so-far
    difference at several budgets, read from the validation histories."""
    ax = ax or _new_ax()
    hist = hist or _histories()
    fig_cfgs = [("qk", 4.0), ("qk", 3.0), ("std", 3.0)]
    budgets = [0.655, 2.0, 3.3, 6.73, 9.9]
    for (mode, p) in fig_cfgs:
        if (mode, p) not in hist:
            continue
        base = hist[(mode, 2.0)] if (mode, 2.0) in hist else hist.get(("qk", 2.0))
        gaps = []
        for T in budgets:
            a = best_at(hist[(mode, p)], T)
            b = best_at(base, T)
            if a is not None and b is not None:
                gaps.append((T, a - b))
        if gaps:
            ax.plot([t for t, _ in gaps], [d for _, d in gaps], marker="o",
                    color=COLOR[mode], label=f"{MODE_LABEL[mode]} p={_plabel(p)}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Training budget (B tokens)")
    ax.set_ylabel(r"best-so-far$(p) - $best-so-far$(p=2)$" + "\n" + r"(negative: $p$ better)")
    ax.set_title(r"GPT-2 small: advantage of $p>2$ over $p=2$ across budgets")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)


def _new_ax():
    return plt.subplots(figsize=(6.0, 4.0))[1]


def _histories():
    """(mode, p) -> list of (tokens_B, val_loss) per run."""
    out = defaultdict(list)
    for (mode, p), dirs in DIRS.items():
        for d in dirs:
            for fp in glob.glob(os.path.join(d, "*.json")):
                try:
                    r = json.load(open(fp))
                except (OSError, ValueError):
                    continue
                rp = float(r.get("p", 0))
                if rp >= 1e6:
                    rp = float("inf")
                if r.get("mode") != mode or rp != p:
                    continue
                vh = r.get("val_history") or []
                if not vh:
                    continue
                eff = r["total_tokens"] / r["max_steps"]
                out[(mode, p)].append(
                    ([h["step"] * eff / 1e9 for h in vh], [h["val_loss"] for h in vh]))
    return out


def best_at(hist, T):
    """Mean best-so-far across runs at budget T."""
    vals = []
    for xs, ys in hist:
        c = [y for x, y in zip(xs, ys) if x <= T + 1e-9]
        if c:
            vals.append(min(c))
    return float(np.mean(vals)) if vals else None


def fig_evolution(out_dir):
    """Validation-loss curves per family, with the budget sweep as separate
    panels: shows where the early advantage of p>2 turns around."""
    hist = _histories()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, mode in zip(axes, ("qk", "std")):
        ps = sorted(p for (m, p) in hist if m == mode)
        cmap = matplotlib.colormaps["viridis"]
        for i, p in enumerate(ps):
            xs, ys = _mean_curve(hist[(mode, p)])
            ax.plot(xs, ys, color=cmap(i / max(1, len(ps) - 1)), lw=1.4,
                    label=f"p={_plabel(p)}")
        ax.set_xscale("log")
        ax.set_xlabel("Tokens (B, log)")
        ax.set_title(MODE_LABEL[mode], fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation loss")
    axes[0].legend(fontsize=6.5, ncol=2, loc="upper right")
    fig.suptitle("Validation-curve evolution with p and budget, GPT-2 small", y=1.02)
    save(fig, out_dir, "fig_evolution_gpt2-small_10B")


def _mean_curve(runs):
    if not runs:
        return [], []
    step_b = 0.2  # eval interval in B tokens (200 steps x 131072)
    max_len = min(len(x) for x, _ in runs)
    xs = runs[0][0][:max_len]
    ys = np.mean([y[:max_len] for _, y in runs], axis=0)
    return xs, ys


def _seed_histories(dirs_map, mode, p):
    """seed -> (tokens_B, val_loss) for one configuration, without duplicates"""
    out = {}
    for d in dirs_map[(mode, p)]:
        for fp in glob.glob(os.path.join(d, "*.json")):
            r = json.load(open(fp))
            rp = float(r.get("p", 0))
            if rp >= 1e6:
                rp = float("inf")
            if r.get("mode") != mode or rp != p or r.get("diverged"):
                continue

            # A seed found in two folders would be counted twice in the mean
            if r["seed"] in out:
                raise ValueError(f"seed {r['seed']} of {mode} p={p} appears twice, in {d}")
            vh = r["val_history"]
            tokens_per_step = r["total_tokens"] / r["max_steps"]
            out[r["seed"]] = (np.array([h["step"] * tokens_per_step / 1e9 for h in vh]),
                              np.array([h["val_loss"] for h in vh]))
    return out


def _smoothed_best_so_far(losses):
    """The metric of the tables, recomputed on the curve cut at every evaluation"""
    return np.array([_rolling_median(losses[:i + 1]).min() for i in range(len(losses))])


def _gap_along_training(dirs_map):
    """Paired gap std p2 minus qk p2 at every evaluation, mean and standard error over seeds"""
    qk = _seed_histories(dirs_map, "qk", 2.0)
    std = _seed_histories(dirs_map, "std", 2.0)
    seeds = sorted(set(qk) & set(std))

    # Both families evaluate at the same steps, so the curves pair point by point
    n_evals = min(min(len(qk[s][1]), len(std[s][1])) for s in seeds)
    tokens = qk[seeds[0]][0][:n_evals]
    gaps = np.array([_smoothed_best_so_far(std[s][1])[:n_evals]
                     - _smoothed_best_so_far(qk[s][1])[:n_evals] for s in seeds])

    sem = gaps.std(axis=0, ddof=1) / math.sqrt(len(seeds))
    return tokens, gaps.mean(axis=0), sem, seeds


def _gap_655m(model):
    """Gap between the table means of std p2 and qk p2 in the 655M-token campaign"""
    means = {}
    for mode in ("qk", "std"):
        dirs_map = {(mode, 2.0): DIRS_655M[model]}
        runs = [r for r in _seed_histories(dirs_map, mode, 2.0).values()]
        means[mode] = np.mean([_rolling_median(losses).min() for _, losses in runs])
    return means["std"] - means["qk"]


def fig_gap_budget(out_dir):
    """Advantage of query-key normalization over standard attention, both at
    p=2, along the ten-billion-token runs of the two model sizes"""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    sizes = [("gpt2-small", "GPT-2 small", DIRS, "tab:blue"),
             ("gpt2-medium", "GPT-2 medium", DIRS_MEDIUM, "tab:purple")]

    for model, label, dirs_map, color in sizes:
        tokens, gap, sem, seeds = _gap_along_training(dirs_map)
        print(f"{label}: paired gap over seeds {seeds}, "
              f"{gap[np.searchsorted(tokens, 0.655)]:.4f} at 0.655B, "
              f"{gap[np.searchsorted(tokens, 2.0)]:.4f} at 2B, "
              f"{gap[np.searchsorted(tokens, 5.0)]:.4f} at 5B, {gap[-1]:.4f} at the end")

        # Mean curve with one standard error, and the separate short-budget runs
        ax.plot(tokens, gap, color=color, lw=1.6, label=f"{label}, {len(seeds)} seeds")
        ax.fill_between(tokens, gap - sem, gap + sem, color=color, alpha=0.2, lw=0)
        short_gap = _gap_655m(model)
        print(f"{label}: gap of the separate 655M-token runs {short_gap:.4f}")
        ax.plot([0.655], [short_gap], marker="D", ls="", color=color, mfc="white", mew=1.5,
                markersize=7)

    # One legend entry explains the hollow markers of both sizes
    ax.plot([], [], marker="D", ls="", color="gray", mfc="white", mew=1.5,
            label="Separate 655M-token runs")
    # Log axis from 0.3B, which leaves out the first steps of training
    ax.set_xscale("log")
    ax.set_xlim(0.3, 10.5)
    ax.set_xticks([0.655, 1, 2, 5, 10])
    ax.set_xticklabels(["0.655", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Training tokens (B, log scale)")
    ax.set_ylabel("Standard minus normalized loss at $p=2$\n(positive: normalization better)")
    ax.set_title("Gap between the families along training")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    save(fig, out_dir, "fig_gap_budget")


def save(fig, out_dir, base):
    for ext in (".pdf", ".png"):
        fp = os.path.join(out_dir, f"{base}{ext}")
        fig.savefig(fp, dpi=200, bbox_inches="tight")
    print(f"wrote {base}.pdf and {base}.png")
    plt.close(fig)


def _plabel(p):
    return r"$\infty$" if math.isinf(p) else f"{p:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--skip-evolution", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    by_cfg = load_10b(metric="smoothed")
    print("10B configs loaded:", {k: len(v) for k, v in sorted(by_cfg.items())})
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    _panel(ax, by_cfg,
           title="GPT-2 small, 10B tokens: smoothed best validation loss against $p$",
           ylabel="Smoothed best val loss")
    save(fig, args.out_dir, "fig_bestval_gpt2-small_10B")
    fig2, ax2 = plt.subplots(figsize=(6.0, 4.0))
    draw_washout(ax2)
    save(fig2, args.out_dir, "fig_washout_gpt2-small")
    fig_bestval_medium(args.out_dir, metric="smoothed")
    fig_gap_budget(args.out_dir)
    if not args.skip_evolution:
        fig_evolution(args.out_dir)


if __name__ == "__main__":
    main()
