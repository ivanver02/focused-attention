#!/usr/bin/env bash
#SBATCH -p gpu_partition
#SBATCH --job-name=lp_fineweb
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=02:00:00
#SBATCH --error=logs/lp_fineweb.%j.err
#SBATCH --output=logs/lp_fineweb.%j.out

set -euo pipefail
export PATH="$FSCRATCH/conda_envs/lp/bin:$PATH"

WORK="$FSCRATCH/focused_attention"
cd "$WORK"
mkdir -p logs

DATA_FILES="${DATA_FILES:-}"
if [ -n "$DATA_FILES" ]; then
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    DF_ARGS=(--data_files "$DATA_FILES")
else
    DF_ARGS=()
fi

python -u -m src.training.prepare_fineweb --num_shards "${NUM_SHARDS:-100}" \
    --num_threads "${NUM_THREADS:-8}" --batch_docs "${BATCH_DOCS:-2000}" "${DF_ARGS[@]}"
