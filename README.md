# Focused attention in neural transformers by ℓp normalization

This repository contains the code for the experiments of the paper *Focused
attention in neural transformers by ℓp normalization*, by Ezequiel López-Rubio,
Javier Montes-Pérez, Iván Verdugo-Guerra and Esteban José Palomo, accepted in
*Neural Networks*.

The Euclidean exponent appears in two places of the attention mechanism. One is
the scaling, since the scores are divided by `d_k^(1/2)`. The other one is
query-key normalization (QKNorm), where the queries and keys are projected onto
the ℓ2 unit sphere. The idea behind the paper is to replace that 2 with a free
exponent `p >= 1` in both places, which gives two families of attention:

- `std`, the standard scaling. The logits are `Q K^T / d_k^(1/p)`, and with
  `p = 2` it is the usual scaled dot product.
- `qk`, the ℓp query-key normalization. Here each query and key is divided by
  its ℓp norm, and the logits are `alpha * q_hat^T k_hat`, where `alpha` is a
  learnable gain, one per head. The case `p = 2` is the Euclidean QKNorm.

The limit `p -> inf`, that is, the maximum metric, is passed as `p = 1e9`.

## Implementation

No custom CUDA kernel is needed. Both families call the fused scaled dot-product
attention of PyTorch, which dispatches to FlashAttention, and the exponent only
changes what is passed to it:

```
qk:   softmax(alpha * Qhat Khat^T) V  ==  SDPA(alpha * Qhat, Khat, V, scale=1)
std:  softmax(Q K^T / d_k^(1/p)) V    ==  SDPA(Q, K, V, scale=d_k^(-1/p))
```

In the case of `qk`, the ℓp norm is computed row by row before the call and the
queries are multiplied by the gain. For `std` it is simpler, because `p` is only
in the scalar `scale`. All of this is in `src/model/lp_attention.py`.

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
  figures/plot_logits.py       largest attention logit along training
  tools/enumerate_runs.py      grid of the character-level campaign
  tools/bench_speed.py         throughput of each configuration
slurm/                         launch scripts for the Picasso cluster
```

## Requirements

Python 3.11 or newer is needed. The packages are installed with

```bash
pip install -r requirements.txt
```

We trained the runs of the paper on NVIDIA A100 GPUs with PyTorch 2.14 and
CUDA 13, using bf16 autocast and `torch.compile`.

## Data

The character-level runs read `data/tinyshakespeare.txt`, which is the file
[`input.txt`](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
of the char-rnn repository.

The GPT-2 runs use the `sample-10BT` subset of FineWeb-Edu, tokenized with the
GPT-2 BPE and saved in shards in `data/edu_fineweb10B/`. The file names of the
shards have `train` or `val` in them. In order to build them:

```bash
python -m src.training.prepare_fineweb --out_dir data/edu_fineweb10B
```

There is also a downstream evaluation, which is optional. It needs
`data/hellaswag_val.jsonl` for HellaSwag and `data/lambada_openai_val.jsonl` for
LAMBADA, and the paths are passed with `--hellaswag` and `--lambada`.

## Running

Each process trains one configuration and, when it finishes, writes a JSON
record with the validation history and the attention metrics. If that record
already exists, the run is skipped.

For example, this is one fold and one seed at the character level:

```bash
python -m src.training.train_char --arch nanogpt --mode qk --p 3 --fold 0 --seed 0 \
    --data data/tinyshakespeare.txt --out runs/
```

And this is GPT-2 small with the long budget of the paper:

```bash
python -m src.training.train_gpt2 --model gpt2-small --mode qk --p 2 --k 1 --seed 0 \
    --data data/edu_fineweb10B --out runs_gpt2_10B/ --total_tokens 9900000000 \
    --eff_batch_tokens 131072 --micro_batch 8 --val_every 200 --compile
```

For the short budget, use `--total_tokens 655360000`.

The attention-logit curves needed two more options. With `--probe_logits` the
run also stores the largest attention logit of each layer at every validation,
and in the case of `qk` the gain and the logit bound too. With `--stop_step N`
it stops at step `N`, but the learning-rate schedule is still the one of the
full budget.

We launched the GPT-2 runs on a Slurm cluster with
`slurm/sbatch_picasso_gpt2.sh`. The script reads the configuration from the
environment and saves a checkpoint every 15 minutes. When it reaches the
walltime, it submits itself again:

```bash
MODEL=gpt2-small MODE=qk P=2 SEED=0 TOTAL_TOKENS=9900000000 MICRO=8 \
    sbatch slurm/sbatch_picasso_gpt2.sh
```

Note that the scripts of `slurm/` were written for Picasso, the cluster of the
University of Málaga, and they expect the code and the data under `$FSCRATCH`.
To use them on another cluster it is necessary to change the partition, the
constraint and the paths.

## Analysis and figures

The JSON records of all the runs of the paper are in `results.zip`, which is
attached to the release of this repository. It has to be unpacked at the root,
because the analysis scripts read the records from `results/`. There is one
folder per campaign:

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

At the character level, the paired tests use the raw best validation loss. At
the token level we use a smoothed one, that is, the minimum of a moving median
over eleven evaluations. For example:

```bash
python -m src.stats.stats_analysis results/char
python -m src.stats.stats_analysis results/gpt2-small_10B --metric smoothed
```

The output includes the comparison of every exponent against `p = 2`, with the
Holm correction within each family, and also the gap between the two families at
`p = 2`.

As for the figures, they are built with

```bash
python -m src.figures.make_figures results/char figures/
python -m src.figures.plot_10b figures/ --skip-evolution
python -m src.figures.plot_divergence results/gpt2-small_divergence figures/ \
    --panels loss --stem fig_divergence_std_loss
python -m src.figures.plot_logits results/gpt2-small_logits figures/
```

## License

MIT License, see `LICENSE`.
