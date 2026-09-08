#!/usr/bin/env bash
# ===========================================================================
# Tier-A sweep on Picasso: char-level minGPT / nanoGPT focused-attention study.
# One array task == one (arch, mode, p, fold, seed[, lr]) run from the manifest.
#
# These runs are SMALL (single A100 is plenty). We request ONE GPU per task and
# let the array fan out across the queue. With Flash attention every config is
# ~equal cost, so the whole Tier-A sweep finishes in a few wall-clock hours.
#
# Before submitting:
#   1) module load miniconda
#   2) create env once in fscratch (see docs/picasso_setup.md):
#        cd $FSCRATCH && mkdir -p conda_envs
#        conda create --prefix $FSCRATCH/conda_envs/lp python=3.11 -y
#        source activate $FSCRATCH/conda_envs/lp
#        pip install "torch>=2.4" numpy scipy    # cu12 wheel picks up A100/B200
#   3) python src/enumerate_runs.py       # -> runs_manifest.txt
#   4) N=$(wc -l < runs_manifest.txt)
#   5) mkdir -p logs && sbatch --array=1-$N%64 slurm/sbatch_picasso_tierA.sh
#      (64 concurrent tasks; the logs/ path is relative to the submit dir)
# ===========================================================================
#SBATCH --job-name=lp_tierA
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --gres=gpu:A100:1
#SBATCH --constraint=dgx
#SBATCH --time=01:00:00
#SBATCH --error=logs/lp_tierA.%A_%a.err
#SBATCH --output=logs/lp_tierA.%A_%a.out

set -euo pipefail
module load miniconda
source activate "$FSCRATCH/conda_envs/lp"

WORK="$FSCRATCH/focused_attention"          # code + data live here (fast scratch)
cd "$WORK"
mkdir -p logs runs

# Pick this task's line from the manifest.
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" runs_manifest.txt)
echo "TASK ${SLURM_ARRAY_TASK_ID}: $LINE"

time python src/train_char.py $LINE \
    --data "$WORK/data/tinyshakespeare.txt" \
    --out  "$WORK/runs"

# NOTE: copy $WORK/runs back to $HOME after the array finishes (fscratch is purged):
#   cp -r $WORK/runs $HOME/focused_attention_results/
