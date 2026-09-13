"""
Live status of in-flight runs, parsed straight from the Slurm logs.

    python -m src.monitor.watch_runs                 # only jobs still in squeue
    python -m src.monitor.watch_runs --include-finished
    python -m src.monitor.watch_runs --watch 60

By default it asks squeue for the running job ids and keeps only those logs, so
a cancelled or finished job no longer shows up just because its log was written
recently. Logs are also stitched across requeues: a job resumes from the step
the previous chunk checkpointed, and the chain is followed backwards so val and
best cover the whole run, not just the current 2 h chunk. The char-level array
writes nothing per step and is better followed with squeue.
"""

import argparse
import glob
import math
import os
import time

from src.common.logs import parse, chain, running_ids, summarize, plabel


def fmt(rec):
    eta = "-" if not math.isfinite(rec["eta_h"]) else f"{rec['eta_h']:>5.1f}h"
    return (f"{rec['job']:>8} {rec['model']:>10} {rec['mode']:>9} {plabel(rec['p']):>4} "
            f"{rec['step']:>7} {rec['gbtok']:>6.2f} {rec['val']:>8.4f} {rec['best']:>8.4f} "
            f"{rec['val'] - rec['best']:>+7.4f} {rec['gn']:>9.2f} {rec['gnmax']:>9.2f} "
            f"{rec['chunks']:>3} {eta:>6}  {rec['flag']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir", nargs="?", default="logs")
    ap.add_argument("--include-finished", action="store_true",
                    help="ignore squeue and use the mtime window instead")
    ap.add_argument("--since-min", type=float, default=120,
                    help="mtime window when squeue is unavailable or --include-finished")
    ap.add_argument("--mode", default=None, help="restrict to one mode")
    ap.add_argument("--p", type=float, default=None, help="restrict to one p")
    ap.add_argument("--squeue", default=None,
                    help="custom squeue command, e.g. 'squeue -tr' (your cluster wraps squeue)")
    ap.add_argument("--debug", action="store_true", help="show the job ids squeue returned")
    ap.add_argument("--watch", type=float, default=0,
                    help="refresh every N seconds instead of printing once")
    args = ap.parse_args()
    if args.p is not None and args.p >= 1e6:
        args.p = float("inf")

    header = (f"{'job':>8} {'model':>10} {'mode':>9} {'p':>4} "
              f"{'step':>7} {'tokens':>6} {'val':>8} {'best':>8} "
              f"{'dVal':>7} {'gn':>9} {'gnMax':>9} {'ck':>3} {'ETA':>6}  flag")
    while True:
        now = time.time()
        files = [r for r in (parse(p) for p in glob.glob(os.path.join(args.log_dir, "*.out")))
                 if r is not None]
        by_meta = {}
        for r in files:
            by_meta.setdefault(r["meta"], []).append(r)

        squeue_args = args.squeue.split() if args.squeue else None
        live = running_ids(squeue_args)
        if args.debug:
            print(f"[debug] squeue ids: {sorted(live) if live else live}")
        if args.include_finished or live is None:
            if live is None and not args.include_finished:
                print("[warn] squeue unavailable; falling back to the mtime window")
            heads = [r for r in files
                     if args.since_min <= 0 or now - r["mtime"] <= args.since_min * 60]
        else:
            heads = [r for r in files if r["job"] in live]

        chains = [(h,) + chain(h, by_meta) for h in heads]
        covered = {p for _, _, _, linked in chains for p in linked[1:]}
        recs = []
        for head, rows, chunks, _ in chains:
            if head["path"] in covered:
                continue
            rec = summarize(head, rows, chunks)
            if args.mode and rec["mode"] != args.mode:
                continue
            if args.p is not None and rec["p"] != args.p:
                continue
            recs.append(rec)
        recs.sort(key=lambda r: (r["mode"], r["p"], r["step"]))

        if args.watch:
            os.system("cls" if os.name == "nt" else "clear")
        src = "squeue" if (live is not None and not args.include_finished) else "mtime"
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  ({len(recs)} live runs, {src})")
        print(header)
        print("-" * len(header))
        for rec in recs:
            print(fmt(rec))
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
