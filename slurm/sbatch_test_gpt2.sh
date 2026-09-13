#!/usr/bin/env bash
#SBATCH -p gpu_partition
#SBATCH --job-name=test_gpt2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=00:15:00
#SBATCH --error=logs/test_gpt2.%J.err
#SBATCH --output=logs/test_gpt2.%J.out

set -euo pipefail
export PATH="$FSCRATCH/conda_envs/lp/bin:$PATH"

WORK="$FSCRATCH/focused_attention"
cd "$WORK"
mkdir -p logs runs_test

echo "Starting quick GPT-2 Small calibration on 1 GPU..."

python -m src.training.train_gpt2 \
    --model gpt2-small \
    --mode qk \
    --p 4 \
    --fold 0 \
    --seed 0 \
    --data "$WORK/data/edu_fineweb10B" \
    --hellaswag "$WORK/data/hellaswag_val.jsonl" \
    --hellaswag_limit 20 \
    --eff_batch_tokens 131072 \
    --total_tokens 2621440 \
    --micro_batch 16 \
    --val_every 10 \
    --val_steps 5 \
    --compile \
    --out "$WORK/runs_test"
