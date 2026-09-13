# Expand the experimental grid into a flat manifest for the SLURM array job

"""
One line per run, looked up by SLURM_ARRAY_TASK_ID. Writes
runs_manifest.txt, where each line is a set of CLI flags for
src/training/train_char.py. Edit the grids below to change the design.
"""

import sys

# Fine grid covering p in [1, 8] and p = inf (encoded as 1e9)
P_GRID = [1, 1.5, 2, 2.5, 3, 3.5, 4, 6, 8, 1e9]
FOLDS = range(5)          # 5-fold CV
SEEDS = range(3)          # 3 seeds per fold

# Main families over the fine grid, plus the RMSNorm-QK and IKA baselines at their comparable settings
GRID = []
for arch in ["mingpt", "nanogpt"]:
    for mode in ["qk", "std"]:
        for p in P_GRID:
            for f in FOLDS:
                for s in SEEDS:
                    GRID.append(dict(arch=arch, mode=mode, p=p, fold=f, seed=s))
    for mode in ["rmsnorm_qk", "ika"]:
        pset = [2] if mode == "rmsnorm_qk" else [2, 4]
        for p in pset:
            for f in FOLDS:
                for s in SEEDS:
                    GRID.append(dict(arch=arch, mode=mode, p=p, fold=f, seed=s))

# Learning rate stability study: evaluates convergence and divergence behavior across learning rates.
# The default LR, 1e-3, already exists in the main grid and is skipped here.
LR_GRID = [1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2]
for mode in ["qk", "std"]:
    for p in [2, 4]:
        for lr in LR_GRID:
            if lr == 1e-3:
                continue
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
