#!/usr/bin/env bash
#SBATCH -p gpu_partition
#SBATCH --job-name=lp_gpt2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=02:00:00
#SBATCH --error=logs/lp_gpt2_%x.%J.err
#SBATCH --output=logs/lp_gpt2_%x.%J.out

set -euo pipefail
export PYTHONUNBUFFERED=1
export PATH="${LP_ENV:-$FSCRATCH/conda_envs/lp}/bin:$PATH"

WORK="$FSCRATCH/focused_attention"
cd "$WORK"

MODEL="${MODEL:-gpt2-small}"
MODE="${MODE:-qk}"
P="${P:-4}"
FOLD="${FOLD:-0}"
SEED="${SEED:-0}"
TOTAL_TOKENS="${TOTAL_TOKENS:-655360000}"   # 5000 steps of 131,072 tokens
MICRO="${MICRO:-16}"
FP32="${FP32:-0}"
K="${K:-1}"
NGPU="${NGPU:-1}"
CPUS="${CPUS:-8}"
MEM="${MEM:-32gb}"
MAX_LR="${MAX_LR:-6e-4}"
MIN_LR="${MIN_LR:-6e-5}"
SUFFIX="${SUFFIX:-}"
if [ "${LP_INIT_MODE:-dk}" = "EqualStart" ] && [[ "${SUFFIX}" != *"EqualStart"* ]]; then
    SUFFIX="${SUFFIX}_EqualStart"
fi
LAMBADA="${LAMBADA:-$WORK/data/lambada_openai_val.jsonl}"
mkdir -p logs "$WORK/runs_gpt2${SUFFIX}" "$WORK/checkpoints${SUFFIX}"

LAMBADA_ARGS=""
[ -f "$LAMBADA" ] && LAMBADA_ARGS="--lambada $LAMBADA" || true

FP32_ARGS=""
[ "$FP32" = "1" ] && FP32_ARGS="--fp32"

# Logit monitoring runs stop early on the schedule of the full budget
PROBE_ARGS=""
[ "${PROBE:-0}" = "1" ] && PROBE_ARGS="--probe_logits"
[ -n "${STOP_STEP:-}" ] && PROBE_ARGS="$PROBE_ARGS --stop_step $STOP_STEP"

if [ "$NGPU" -gt 1 ]; then
    LAUNCH="torchrun --standalone --nproc_per_node=$NGPU"
else
    LAUNCH="python"
fi

echo "run: model=$MODEL mode=$MODE p=$P fold=$FOLD seed=$SEED tokens=$TOTAL_TOKENS ngpu=$NGPU"

if $LAUNCH -m src.training.train_gpt2 \
    --model "$MODEL" --mode "$MODE" --p "$P" --fold "$FOLD" --seed "$SEED" --k "$K" \
    --data "$WORK/data/edu_fineweb10B" \
    --hellaswag "$WORK/data/hellaswag_val.jsonl" $LAMBADA_ARGS \
    --eff_batch_tokens 131072 \
    --total_tokens "$TOTAL_TOKENS" --micro_batch "$MICRO" \
    --max_lr "$MAX_LR" --min_lr "$MIN_LR" \
    --val_every "${VAL_EVERY:-200}" --val_steps "${VAL_STEPS:-20}" \
    --compile $FP32_ARGS $PROBE_ARGS \
    --out "$WORK/runs_gpt2${SUFFIX}" --ckpt_dir "$WORK/checkpoints${SUFFIX}"
then
    code=0
else
    code=$?
fi

# Exit code 3 means the trainer stopped cleanly at the walltime with a fresh
# checkpoint; requeue so the run continues from where it left off
if [ "${AUTO_REQUEUE:-1}" = "1" ] && [ "$code" -eq 3 ]; then
    end="${SLURM_JOB_END_TIME:-0}"; start="${SLURM_JOB_START_TIME:-0}"
    if [ "${end:-0}" -gt 0 ] 2>/dev/null && [ "${start:-0}" -gt 0 ] 2>/dev/null; then
        secs=$((end - start))
    else
        secs=7200
    fi
    printf -v TL '%02d:%02d:%02d' $((secs / 3600)) $(((secs % 3600) / 60)) $((secs % 60))
    echo "[auto] run not finished; resubmitting with --time=$TL"
    sbatch --export=ALL --time="$TL" \
        --qos="${QOS:-${SLURM_JOB_QOS:-short}}" \
        --gres=gpu:$NGPU --cpus-per-task=$CPUS --mem=$MEM \
        "$WORK/slurm/sbatch_picasso_gpt2.sh"
    code=0
fi

if [ "$code" -ne 0 ]; then
    echo "[error] trainer exited with code $code"
fi
exit "$code"
