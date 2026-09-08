#!/usr/bin/env bash
# ===========================================================================
# Tier B/C: token-level GPT-2 focused-attention runs on Picasso.
# One SLURM job == one full training run on ONE GPU node (8 GPUs via DDP).
#
# Uses torchrun with one process per GPU on a single node. Pick the node type:
#   exa  (8x A100)  -> --constraint=dgx  --gres=gpu:A100:8   (easier to get)
#   blk  (8x B200)  -> --constraint=blk  --gres=gpu:B200:8   (much faster)
# Per the SCBI guidance: <=16 cores/GPU and ~109 GB RAM/GPU on exa
# (~427 GB/GPU on blk). Here: 8 GPUs -> 64 cores, ~700 GB (exa-sized).
#
# One-time setup on the login node (see docs/picasso_setup.md):
#   module load miniconda
#   conda create --prefix $FSCRATCH/conda_envs/lp python=3.11 -y
#   source activate $FSCRATCH/conda_envs/lp
#   pip install "torch>=2.4" numpy scipy tiktoken
#   python -c "import tiktoken; tiktoken.get_encoding('gpt2')"   # pre-cache BPE
#   # HellaSwag val set (one time):
#   wget -O $FSCRATCH/data/hellaswag_val.jsonl \
#     https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl
#   # FineWeb-Edu shards: reuse your edu_fineweb10B .npy shards in $FSCRATCH/data/edu_fineweb10B
#
# Submit one config, e.g. GPT-2 small, QK, p=4, fold 0:
#   sbatch --export=ALL,MODEL=gpt2-small,MODE=qk,P=4,FOLD=0,SEED=0 slurm/sbatch_picasso_gpt2.sh
# Or sweep a small set with a wrapper loop over sbatch --export=...
# ===========================================================================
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

# Defaults (override via --export=ALL,VAR=...)
MODEL="${MODEL:-gpt2-small}"
MODE="${MODE:-qk}"
P="${P:-4}"
FOLD="${FOLD:-0}"
SEED="${SEED:-0}"
TOTAL_TOKENS="${TOTAL_TOKENS:-10000000000}"   # 10B (full GPT-2 reproduction)
MICRO="${MICRO:-16}"                          # seqs/GPU/microstep (lower if OOM)

# Number of GPUs actually allocated to this job. SLURM_GPUS_ON_NODE is the
# allocated-GPU count on this node; fall back to the GPUs CUDA can see
# (cgroup-isolated to the job), else assume a full 8-GPU node:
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
    --hellaswag "$WORK/data/hellaswag_val.jsonl" \
    --total_tokens "$TOTAL_TOKENS" --micro_batch "$MICRO" \
    --compile \
    --out "$WORK/runs_gpt2"

# fscratch is purged periodically — copy results back to HOME:
cp -r "$WORK/runs_gpt2" "$HOME/focused_attention_results_gpt2_$(date +%F)" || true
