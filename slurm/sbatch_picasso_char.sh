#!/usr/bin/env bash
#SBATCH -p gpu_partition
#SBATCH --job-name=lp_char
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --exclude=exa01,exa03,exa04
#SBATCH --time=00:20:00
#SBATCH --error=logs/lp_char.%A_%a.err
#SBATCH --output=logs/lp_char.%A_%a.out

set -euo pipefail
export PATH="${LP_ENV:-$FSCRATCH/conda_envs/lp}/bin:$PATH"

WORK="$FSCRATCH/focused_attention"
cd "$WORK"

SUFFIX="${SUFFIX:-}"
if [ "${LP_INIT_MODE:-dk}" = "EqualStart" ] && [[ "${SUFFIX}" != *"EqualStart"* ]]; then
    SUFFIX="${SUFFIX}_EqualStart"
fi
OUT="$WORK/runs${SUFFIX}"
mkdir -p logs "$OUT"

MANIFEST="${MANIFEST:-runs_manifest.txt}"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
echo "TASK ${SLURM_ARRAY_TASK_ID}: $LINE"
echo "LP_INIT_MODE=${LP_INIT_MODE:-dk}  OUT=$OUT"

time python -m src.training.train_char $LINE \
    --data "$WORK/data/tinyshakespeare.txt" \
    --out  "$OUT"
