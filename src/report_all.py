"""
One-shot status of everything: the runs still going (parsed from the Slurm
logs, only jobs in squeue) and the ones already finished (their JSON records),
both with progress.

    python src/report_all.py
    python src/report_all.py --dirs "runs_gpt2_10B*" --logs logs
    python src/report_all.py --finished-only
"""

import argparse
import glob
import json
import math
import os

from watch_runs import parse, chain, running_ids, summarize


def plabel(p):
    return "inf" if p == float("inf") else f"{p:g}"


def norm_p(p):
    try:
        return float("inf") if float(p) >= 1e6 else float(p)
    except (TypeError, ValueError):
        return float("nan")


def load_records(dirs):
    recs = []
    for d in dirs:
        pats = glob.glob(d) if any(c in d for c in "*?[") else [d]
        for base in pats:
            for f in glob.glob(os.path.join(base, "*.json")):
                try:
                    with open(f) as fh:
                        r = json.load(fh)
                except (OSError, ValueError):
                    continue
                r["_dir"] = os.path.basename(base)
                recs.append(r)
    return recs


def live_runs(log_dir):
    files = [r for r in (parse(p) for p in glob.glob(os.path.join(log_dir, "*.out")))
             if r is not None]
    by_meta = {}
    for r in files:
        by_meta.setdefault(r["meta"], []).append(r)
    live = running_ids()
    heads = [f for f in files if live is None or f["job"] in live]
    chains = [(h,) + chain(h, by_meta) for h in heads]
    covered = {q for _, _, _, linked in chains for q in linked[1:]}
    out = []
    for h, rows, chunks, _ in chains:
        if h["path"] in covered:
            continue
        out.append(summarize(h, rows, chunks))
    out.sort(key=lambda r: (r["mode"], r["p"], r["job"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--dirs", nargs="*",
                    default=["runs_gpt2_10B*", "runs_gpt2_EqualStart", "runs_EqualStart", "runs"])
    ap.add_argument("--finished-only", action="store_true")
    ap.add_argument("--running-only", action="store_true")
    args = ap.parse_args()

    if not args.finished_only:
        runs = live_runs(args.logs)
        head = (f"{'job':>8} {'model':>10} {'mode':>5} {'p':>4} {'seed':>4} "
                f"{'step':>7} {'tokens':>6} {'val':>8} {'best':>8} {'gn':>7} "
                f"{'gnMax':>9} {'ETA':>6}  flag")
        print(f"=== RUNNING ({len(runs)}) ===")
        print(head)
        print("-" * len(head))
        for r in runs:
            eta = "-" if not math.isfinite(r["eta_h"]) else f"{r['eta_h']:.1f}h"
            print(f"{r['job']:>8} {r['model']:>10} {r['mode']:>5} {plabel(r['p']):>4} "
                  f"{'':>4} {r['step']:>7} {r['gbtok']:>6.2f} {r['val']:>8.4f} "
                  f"{r['best']:>8.4f} {r['gn']:>7.2f} {r['gnmax']:>9.2f} {eta:>6}  {r['flag']}")
        print()

    if args.running_only:
        return
    recs = load_records(args.dirs)
    recs.sort(key=lambda r: (r["_dir"], r.get("mode", ""), norm_p(r.get("p")),
                             r.get("seed", 0)))
    head = (f"{'dir':>14} {'model':>10} {'mode':>5} {'p':>4} {'seed':>4} "
            f"{'step':>12} {'tokens':>7} {'best':>8} {'last':>8} {'div':>5} {'wall':>6}")
    print(f"=== FINISHED ({len(recs)}) ===")
    print(head)
    print("-" * len(head))
    for r in recs:
        vh = r.get("val_history") or []
        last_step = vh[-1].get("step", vh[-1].get("iter", 0)) if vh else 0
        last_val = vh[-1].get("val_loss", float("nan")) if vh else float("nan")
        ms = r.get("max_steps") or 0
        model = r.get("model") or r.get("arch", "?")
        print(f"{r['_dir']:>14} {model:>10} {r.get('mode','?'):>5} "
              f"{plabel(norm_p(r.get('p'))):>4} {r.get('seed',0):>4} "
              f"{last_step:>7}/{ms:<4} {r.get('total_tokens',0)/1e9:>6.2f}B "
              f"{r.get('best_val_loss',float('nan')):>8.4f} {last_val:>8.4f} "
              f"{'yes' if r.get('diverged') else 'no':>5} {r.get('wall_s',0)/3600:>5.1f}h")


if __name__ == "__main__":
    main()
