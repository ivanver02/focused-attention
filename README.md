# Focused attention in neural transformers by ℓp normalization

This repository contains the code of the experiments of the paper *Focused
attention in neural transformers by ℓp normalization*, by Ezequiel López-Rubio,
Javier Montes-Pérez, Iván Verdugo-Guerra and Esteban José Palomo, accepted in
*Neural Networks*.

Scaled dot-product attention uses the Euclidean exponent in two places. The
scores are divided by `d_k^(1/2)`, and in query-key normalization (QKNorm) the
queries and keys are projected onto the ℓ2 unit sphere. In this work the
exponent 2 is replaced by a free exponent `p >= 1` in both places, which gives
two families of attention:

- **Standard scaling** (`std`), with logits `Q K^T / d_k^(1/p)`. For `p = 2` it
  is the usual scaled dot product.
- **ℓp query-key normalization** (`qk`). Each query and key is divided by its
  ℓp norm and the logits are `alpha * q_hat^T k_hat`, with a learnable gain
  `alpha` per head. For `p = 2` it is Euclidean QKNorm.

The limit `p -> inf`, that is, the maximum metric, is passed as `p = 1e9`.

## Implementation

There is no custom CUDA kernel. Both families call the fused scaled dot-product
attention of PyTorch, which dispatches to FlashAttention, and the exponent only
changes what is passed to it:

```
qk:   softmax(alpha * Qhat Khat^T) V  ==  SDPA(alpha * Qhat, Khat, V, scale=1)
std:  softmax(Q K^T / d_k^(1/p)) V    ==  SDPA(Q, K, V, scale=d_k^(-1/p))
```

In the case of `qk`, the ℓp norm is a row-wise reduction computed before the
call and the gain is folded into the queries. In the case of `std`, the
exponent only changes the scalar `scale`. Everything is in
`src/model/lp_attention.py`.

## Repository layout

```
src/
  model/lp_attention.py        both families, the RMSNorm-QK reference and the
                               Implicit Kernel Attention baseline
  training/train_char.py       character-level GPT on Tiny Shakespeare, k-fold
  training/train_gpt2.py       GPT-2 small and medium on FineWeb-Edu shards
  training/prepare_fineweb.py  tokenization of FineWeb-Edu into uint16 shards
  stats/stats_analysis.py      paired tests against p = 2 with Holm correction
  figures/make_figures.py      character-level and 655M-token figures
  figures/plot_10b.py          ten-billion-token figures
  figures/plot_divergence.py   loss and gradient norm of the diverging runs
  tools/enumerate_runs.py      grid of the character-level campaign
  tools/bench_speed.py         throughput of each configuration
slurm/                         launch scripts for the Picasso cluster
```

## Requirements

Python 3.11 or newer, and

```bash
pip install -r requirements.txt
```

The runs of the paper were trained with PyTorch 2.14 and CUDA 13 on NVIDIA A100
GPUs, with bf16 autocast and `torch.compile`.

## Data

- Character level: `data/tinyshakespeare.txt`, which is the file
  [`input.txt`](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
  of the char-rnn repository.
- Token level: GPT-2 BPE shards of the `sample-10BT` subset of FineWeb-Edu in
  `data/edu_fineweb10B/`, with `train` or `val` in the file names. They are
  built with

  ```bash
  python -m src.training.prepare_fineweb --out_dir data/edu_fineweb10B
  ```

- Downstream evaluation: `data/hellaswag_val.jsonl` for HellaSwag and
  `data/lambada_openai_val.jsonl` for LAMBADA. Both are optional, and they are
  passed with `--hellaswag` and `--lambada`.

## Running

Each process trains one configuration and writes one JSON record with the
validation history and the attention metrics. If the record already exists,
the run is skipped.

Character level, for one fold and one seed:

```bash
python -m src.training.train_char --arch nanogpt --mode qk --p 3 --fold 0 --seed 0 \
    --data data/tinyshakespeare.txt --out runs/
```

GPT-2 small with the long budget of the paper:

```bash
python -m src.training.train_gpt2 --model gpt2-small --mode qk --p 2 --k 1 --seed 0 \
    --data data/edu_fineweb10B --out runs_gpt2_10B/ --total_tokens 9900000000 \
    --eff_batch_tokens 131072 --micro_batch 8 --val_every 200 --compile
```

For the short budget, `--total_tokens 655360000`. Two more options were used
for the attention-logit curves. `--probe_logits` stores the largest attention
logit of each layer at every validation, together with the gain and the logit
bound in the case of `qk`, and `--stop_step N` stops the run at step `N` with
the learning-rate schedule of the full budget.

On a Slurm cluster, `slurm/sbatch_picasso_gpt2.sh` reads the configuration from
the environment, saves a checkpoint every 15 minutes and submits itself again
when it reaches the walltime:

```bash
MODEL=gpt2-small MODE=qk P=2 SEED=0 TOTAL_TOKENS=9900000000 MICRO=8 \
    sbatch slurm/sbatch_picasso_gpt2.sh
```

Note that the scripts of `slurm/` follow the layout of the Picasso cluster of the
University of Málaga, with code and data under `$FSCRATCH`, so the partition,
the constraint and the paths have to be adapted to other clusters.

## Analysis and figures

The JSON records of every run of the paper are attached to the release of this
repository as `results.zip`. Once unpacked at the root of the repository, the
analysis scripts read them from `results/`, with one folder per campaign:

```
results/
  char/                     character level, nanoGPT
  gpt2-small_655M/          GPT-2 small, 655M tokens
  gpt2-medium_655M/         GPT-2 medium, 655M tokens
  gpt2-small_10B/           GPT-2 small, ten billion tokens
  gpt2-small_10B_lr2e-4/    the same with learning rate 2e-4, standard scaling
  gpt2-medium_10B/          GPT-2 medium, ten billion tokens
  gpt2-small_divergence/    standard scaling at p = 2, 8 and inf, stopped
                            after the large exponents diverge
  gpt2-small_logits/        both families at p = 2, 8 and inf for 15,000 steps,
                            with the largest attention logit at every validation
```

The paired tests use the raw best validation loss at the character level and
the smoothed one, the minimum of a moving median over eleven evaluations, at the
token level. For example:

```bash
python -m src.stats.stats_analysis results/char
python -m src.stats.stats_analysis results/gpt2-small_10B --metric smoothed
```

The output includes the comparison of every exponent against `p = 2` with the
Holm correction within each family, and the gap between the two families at
`p = 2`. The figures are built with

```bash
python -m src.figures.make_figures results/char figures/
python -m src.figures.plot_10b figures/ --skip-evolution
python -m src.figures.plot_divergence results/gpt2-small_divergence figures/ \
    --panels loss --stem fig_divergence_std_loss
python -m src.figures.plot_logits results/gpt2-small_logits figures/
```

## License

This code is released under the MIT License, see `LICENSE`.
