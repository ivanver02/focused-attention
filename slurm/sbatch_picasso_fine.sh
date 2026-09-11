#!/usr/bin/env bash
#SBATCH -p gpu_partition
#SBATCH --job-name=lp_fine
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=01:00:00
#SBATCH --error=logs/lp_fine.%A_%a.err
#SBATCH --output=logs/lp_fine.%A_%a.out

set -euo pipefail
export PATH="$FSCRATCH/conda_envs/lp/bin:$PATH"

WORK="$FSCRATCH/focused_attention"
cd "$WORK"
mkdir -p logs runs

MANIFEST="${MANIFEST:-runs_manifest_fine.txt}"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
echo "TASK ${SLURM_ARRAY_TASK_ID}: $LINE"

time python src/train_char.py $LINE \
    --data "$WORK/data/tinyshakespeare.txt" \
    --out  "$WORK/runs"
