#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Settings are passed through the environment, which sbatch exports by default
export MODEL=gpt2-medium SUFFIX=_10B_medium TOTAL_TOKENS=9900000000 MAX_LR=6e-4 MIN_LR=6e-5
export MICRO=8 FOLD=0 LP_INIT_MODE=dk

for spec in "qk 2 0" "qk 2 1" "qk 2 2" "qk 3 0" "qk 4 0" "qk 1000000000 0" \
            "std 2 0" "std 2 1" "std 2 2" "std 3 0" "rmsnorm_qk 2 0"; do
  set -- $spec
  MODE=$1 P=$2 SEED=$3 sbatch slurm/sbatch_picasso_gpt2.sh </dev/null
done
