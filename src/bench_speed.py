# End-to-end speed benchmark for the revised cost table (R2-1)

"""
Times full train iterations (forward, backward, optimizer step) under bf16
autocast on one GPU for the main (mode, p) grid plus the baselines. With the
Flash path every config should run at the speed of standard attention, and
the result is the measured parity table that replaces the old "3x slower"
Table 4.

  python src/bench_speed.py --arch nanogpt --steps 30 --warmup 10 \
      --data data/tinyshakespeare.txt --out bench_speed.json
"""

import argparse, json, time
import torch

from train_char import ARCHES, GPT, load_folds, get_batch


def time_config(arch, mode, p, data_path, steps, warmup, device, seed=0):
    """
    Average iteration time and tokens per second for one config

    steps is the number of timed iterations, run after `warmup` discarded
    ones so the timer starts on hot kernels
    """
    cfg = dict(ARCHES[arch])
    train, _, vocab = load_folds(data_path, 5, 0)
    gen = torch.Generator().manual_seed(seed)
    model = GPT(vocab, cfg["block_size"], cfg["n_layer"], cfg["n_head"],
                cfg["d_model"], mode, p, cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95))
    use_cuda = device == "cuda"

    # Warm up first and start the timer once kernels and caches are hot
    for it in range(steps + warmup):
        if it == warmup:
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.time()
        x, y = get_batch(train, cfg["block_size"], cfg["batch_size"], device, gen)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    if use_cuda:
        torch.cuda.synchronize()
    dt = time.time() - t0

    # Free the model before the next config, so the GPU memory does not creep
    del model, opt
    if use_cuda:
        torch.cuda.empty_cache()
    return dict(mode=mode, p=p, iter_ms=1000.0 * dt / steps,
                tokens_per_s=steps / dt * cfg["batch_size"] * cfg["block_size"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(ARCHES), default="nanogpt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="bench_speed.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[warn] no GPU visible: timings will not be meaningful")

    # Main families over p plus the two baselines, with ika timed eager as is
    P = [2, 4, 6, 8, float("inf")]
    configs = ([(m, p) for m in ("qk", "std") for p in P]
               + [("rmsnorm_qk", 2.0), ("ika", 2.0)])

    rows = []
    for mode, p in configs:
        rec = time_config(args.arch, mode, p, args.data,
                          args.steps, args.warmup, device)
        rows.append(rec)
        print(f"  {mode:>10} p={p:>4}  {rec['iter_ms']:>8.1f} ms/iter  "
              f"{rec['tokens_per_s']:>12,.0f} tok/s")

    with open(args.out, "w") as f:
        json.dump(dict(arch=args.arch,
                       device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                       results=rows), f, indent=2)

    # Markdown table, ready to paste into the manuscript draft
    print(f"\n| {'mode':>10} | {'p':>4} | {'ms/iter':>8} | {'tokens/s':>12} |")
    print(f"|{'-' * 12}|{'-' * 6}|{'-' * 10}|{'-' * 14}|")
    
    for rec in rows:
        print(f"| {rec['mode']:>10} | {rec['p']:>4} | "
              f"{rec['iter_ms']:>8.1f} | {rec['tokens_per_s']:>12,.0f} |")
    print(f"\nwrote {args.out}")
