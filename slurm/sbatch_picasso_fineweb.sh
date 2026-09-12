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

python -u src/prepare_fineweb.py --num_shards "${NUM_SHARDS:-100}" \
    --num_threads "${NUM_THREADS:-8}" --batch_docs "${BATCH_DOCS:-2000}"
