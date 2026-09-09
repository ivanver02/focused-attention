#!/usr/bin/env bash
# GPT-2 small and medium token-level runs on Picasso (gpt2_small / gpt2_medium).
# One job trains one config on a single node with DDP, one process per GPU.
# Pick the node type:
#   exa (8x A100) -> --constraint=dgx --gres=gpu:A100:8   (easier to get)
#   blk (8x B200) -> --constraint=blk --gres=gpu:B200:8   (much faster)
# SCBI guidance is at most 16 cores and about 109 GB of RAM per GPU on exa,
# about 427 GB on blk. With 8 GPUs that gives 64 cores and ~700 GB on exa.
#
# One-time setup on the login node:
#   module load miniconda
#   conda create --prefix $FSCRATCH/conda_envs/lp python=3.11 -y
#   source activate $FSCRATCH/conda_envs/lp
#   pip install "torch>=2.4" numpy scipy tiktoken
#   python -c "import tiktoken; tiktoken.get_encoding('gpt2')"   # caches the BPE
#   # HellaSwag validation set, download once:
#   wget -O $FSCRATCH/data/hellaswag_val.jsonl \
#     https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl
#   # Reuse the edu_fineweb10B .npy shards already in $FSCRATCH/data/edu_fineweb10B.
#
# Submit one config at a time, for example GPT-2 small, qk, p=4, fold 0:
#   sbatch --export=ALL,MODEL=gpt2-small,MODE=qk,P=4,FOLD=0,SEED=0 slurm/sbatch_picasso_gpt2.sh
# Sweep the rest by looping over the same sbatch call with different values.

#SBATCH --job-name=lp_gpt2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=700gb
#SBATCH --gres=gpu:A100:8
#SBATCH --constraint=dgx
#SBATCH --time=1-00:00:00
#SBATCH --error=logs/lp_gpt2.%J.err
#SBATCH --output=logs/lp_gpt2.%J.out
# For B200 instead, comment the two lines above and use:
##SBATCH --gres=gpu:B200:8
##SBATCH --constraint=blk

set -euo pipefail
module load miniconda
source activate "$FSCRATCH/conda_envs/lp"

WORK="$FSCRATCH/focused_attention"
cd "$WORK"
mkdir -p logs runs_gpt2

# Defaults parameter values, use --export=ALL,VAR=...to override them
MODEL="${MODEL:-gpt2-small}"
MODE="${MODE:-qk}"
P="${P:-4}"
FOLD="${FOLD:-0}"
SEED="${SEED:-0}"
TOTAL_TOKENS="${TOTAL_TOKENS:-10000000000}"   # 10B tokens, the full GPT-2 reproduction
MICRO="${MICRO:-16}"                          # sequences per GPU per microstep, lower on OOM
LAMBADA="${LAMBADA:-}"                        # optional path to lambada_openai_val.jsonl

LAMBADA_ARGS=""
[ -n "$LAMBADA" ] && LAMBADA_ARGS="--lambada $LAMBADA" || true

# GPUs allocated to this job. SLURM_GPUS_ON_NODE holds the count on this node.
# Fall back to what CUDA can see (cgroup-isolated to the job), then assume a full node of 8
NGPU=${SLURM_GPUS_ON_NODE:-0}
if [ "$NGPU" -le 0 ]; then
    NGPU=$( { nvidia-smi -L 2>/dev/null || true; } | wc -l )
fi
if [ "$NGPU" -le 0 ]; then
    NGPU=8
fi
echo "run: model=$MODEL mode=$MODE p=$P fold=$FOLD seed=$SEED gpus=$NGPU"

time torchrun --standalone --nproc_per_node="$NGPU" src/train_gpt2.py \
    --model "$MODEL" --mode "$MODE" --p "$P" --fold "$FOLD" --seed "$SEED" \
    --data "$WORK/data/edu_fineweb10B" \
    --hellaswag "$WORK/data/hellaswag_val.jsonl" $LAMBADA_ARGS \
    --total_tokens "$TOTAL_TOKENS" --micro_batch "$MICRO" \
    --compile \
    --out "$WORK/runs_gpt2"

# As fscratch is purged periodically, the results are copied back to HOME:
cp -r "$WORK/runs_gpt2" "$HOME/focused_attention_results_gpt2_$(date +%F)" || true
