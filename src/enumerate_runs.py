"""
enumerate_runs.py
=================
Expands the experimental grid into a flat manifest (one line per run) so the
SLURM array job only has to look up its line by SLURM_ARRAY_TASK_ID. Keeps the
sweep declarative and reproducible.

Edit GRID below to match the final design. Writes runs_manifest.txt where each
line is a set of CLI flags for train_char.py.
"""
import itertools, sys

# Fine p-grid (R1-6): adds 1.5, 2.5, 6, 8 and the max-metric (encoded as 1e9).
P_GRID = [1, 1.5, 2, 2.5, 3, 4, 6, 8, 1e9]
FOLDS = range(5)          # 5-fold CV (reviewers liked this)
SEEDS = range(3)          # 3 seeds/fold -> 15 paired obs for significance (R1-3)

# Tier-A main families + baselines (R1-4, R1-5).
GRID = []
for arch in ["mingpt", "nanogpt"]:
    for mode in ["qk", "std"]:
        for p in P_GRID:
            for f in FOLDS:
                for s in SEEDS:
                    GRID.append(dict(arch=arch, mode=mode, p=p, fold=f, seed=s))
    # baselines at p=2-equivalent, same folds/seeds
    for mode in ["rmsnorm_qk", "ika"]:
        pset = [2] if mode == "rmsnorm_qk" else [2, 4]
        for p in pset:
            for f in FOLDS:
                for s in SEEDS:
                    GRID.append(dict(arch=arch, mode=mode, p=p, fold=f, seed=s))

# LR-stability sub-study (R2-2): sweep LR for std vs qk at p in {2,4} on nanogpt.
LR_GRID = [1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2]
for mode in ["qk", "std"]:
    for p in [2, 4]:
        for lr in LR_GRID:
            for f in FOLDS:
                for s in [0]:  # one seed is enough to see divergence
                    GRID.append(dict(arch="nanogpt", mode=mode, p=p,
                                     fold=f, seed=s, lr=lr))


def line(cfg):
    parts = [f"--arch {cfg['arch']}", f"--mode {cfg['mode']}",
             f"--p {cfg['p']}", f"--fold {cfg['fold']}", f"--seed {cfg['seed']}"]
    if "lr" in cfg:
        parts.append(f"--lr {cfg['lr']}")
    return " ".join(parts)


if __name__ == "__main__":
    lines = [line(c) for c in GRID]
    with open("runs_manifest.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} runs written to runs_manifest.txt", file=sys.stderr)
