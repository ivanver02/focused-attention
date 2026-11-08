# Expand the character-level grid into a flat manifest for the SLURM array job

"""
One line per run, looked up by SLURM_ARRAY_TASK_ID. Writes
runs_manifest.txt, where each line is a set of CLI flags for
src/training/train_char.py.
"""

import sys

# Exponents of the paper, with p = inf encoded as 1e9
P_GRID = [1, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 6, 8, 1e9]
FOLDS = range(5)
SEEDS = range(10)

# Both families over the grid, and the RMSNorm-QK and IKA references at p = 2
GRID = []
for mode in ["qk", "std"]:
    for p in P_GRID:
        for f in FOLDS:
            for s in SEEDS:
                GRID.append(dict(arch="nanogpt", mode=mode, p=p, fold=f, seed=s))
for mode in ["rmsnorm_qk", "ika"]:
    for f in FOLDS:
        for s in SEEDS:
            GRID.append(dict(arch="nanogpt", mode=mode, p=2, fold=f, seed=s))

# Learning rate study with one seed per fold. The default rate, 1e-3, is
# already in the main grid
LR_GRID = [2e-3, 4e-3, 8e-3, 1.6e-2]
for mode in ["qk", "std"]:
    for p in [2, 4]:
        for lr in LR_GRID:
            for f in FOLDS:
                GRID.append(dict(arch="nanogpt", mode=mode, p=p, fold=f, seed=0, lr=lr))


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
