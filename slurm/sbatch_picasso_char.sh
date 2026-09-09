#!/usr/bin/env bash
# Char-level sweep on Picasso over minGPT and nanoGPT.
# Each array task trains one (arch, mode, p, fold, seed[, lr]) line of the
# manifest. The runs are small, a single A100 is plenty, and with the Flash
# path every config costs about the same, so the whole sweep takes a few
# hours.
#
# One-time environment setup on the login node:
#   module load miniconda
#   conda create --prefix $FSCRATCH/conda_envs/lp python=3.11 -y
#   source activate $FSCRATCH/conda_envs/lp
#   pip install "torch>=2.4" numpy scipy    # cu12 wheel picks up A100/B200
#
# Then build the manifest and submit:
#   python src/enumerate_runs.py            # writes runs_manifest.txt
#   N=$(wc -l < runs_manifest.txt)
#   mkdir -p logs && sbatch --array=1-$N%64 slurm/sbatch_picasso_char.sh
# The %64 cap keeps 64 tasks running at once, and logs/ resolves relative to
# the submit directory.

#SBATCH --job-name=lp_char
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --gres=gpu:A100:1
#SBATCH --constraint=dgx
#SBATCH --time=01:00:00
#SBATCH --error=logs/lp_char.%A_%a.err
#SBATCH --output=logs/lp_char.%A_%a.out

set -euo pipefail
module load miniconda
source activate "$FSCRATCH/conda_envs/lp"

WORK="$FSCRATCH/focused_attention"     # code and data, on fast scratch
cd "$WORK"
mkdir -p logs runs

# Selects this task's line of the manifest.
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" runs_manifest.txt)
echo "TASK ${SLURM_ARRAY_TASK_ID}: $LINE"

time python src/train_char.py $LINE \
    --data "$WORK/data/tinyshakespeare.txt" \
    --out  "$WORK/runs"

# As fscratch gets purged, the runs are copied back to $HOME once the array ends:
#   cp -r $WORK/runs $HOME/focused_attention_results/
