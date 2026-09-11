#!/usr/bin/env bash
#SBATCH -p gpu_partition
#SBATCH --job-name=lp_gpt2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=08:00:00
#SBATCH --error=logs/lp_gpt2_%x.%J.err
#SBATCH --output=logs/lp_gpt2_%x.%J.out

set -euo pipefail
export PATH="$FSCRATCH/conda_envs/lp/bin:$PATH"

WORK="$FSCRATCH/focused_attention"
cd "$WORK"
mkdir -p logs runs_gpt2

MODEL="${MODEL:-gpt2-small}"
MODE="${MODE:-qk}"
P="${P:-4}"
FOLD="${FOLD:-0}"
SEED="${SEED:-0}"
TOTAL_TOKENS="${TOTAL_TOKENS:-655360000}"   # 5000 steps of 131,072 tokens
MICRO="${MICRO:-16}"
LAMBADA="${LAMBADA:-$WORK/data/lambada_openai_val.jsonl}"

LAMBADA_ARGS=""
[ -f "$LAMBADA" ] && LAMBADA_ARGS="--lambada $LAMBADA" || true

echo "run: model=$MODEL mode=$MODE p=$P fold=$FOLD seed=$SEED tokens=$TOTAL_TOKENS"

python src/train_gpt2.py \
    --model "$MODEL" --mode "$MODE" --p "$P" --fold "$FOLD" --seed "$SEED" \
    --data "$WORK/data/edu_fineweb10B" \
    --hellaswag "$WORK/data/hellaswag_val.jsonl" $LAMBADA_ARGS \
    --eff_batch_tokens 131072 \
    --total_tokens "$TOTAL_TOKENS" --micro_batch "$MICRO" \
    --val_every "${VAL_EVERY:-200}" --val_steps "${VAL_STEPS:-20}" \
    --compile \
    --out "$WORK/runs_gpt2"
