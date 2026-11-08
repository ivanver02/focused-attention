"""
Copy the raw Slurm logs of the selected live runs (whole requeue chain) into a
directory, so a divergence is preserved even if the jobs are cancelled later.

    python -m src.tools.collect_divergence logs_divergence/lr2e4 --mode std --p 8 1e9
    python -m src.tools.collect_divergence logs_divergence/x --jobs <jobid> <jobid>

Then, with the jobs already safe:

    python -m src.figures.plot_divergence logs_divergence/lr2e4 figures_divergence/lr2e4 --mode std
"""

import argparse
import glob
import os
import shutil
from collections import defaultdict

from src.common.logs import parse, chain, running_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--mode", action="append", default=None)
    ap.add_argument("--p", type=float, nargs="*", default=None)
    ap.add_argument("--jobs", nargs="*", default=None)
    ap.add_argument("--all", action="store_true", help="include finished runs too")
    ap.add_argument("--no-chain", action="store_true",
                    help="copy only the current chunk, not the whole requeue chain")
    ap.add_argument("--force", action="store_true",
                    help="overwrite files already present in the target")
    args = ap.parse_args()
    if args.p is not None:
        args.p = [float("inf") if p >= 1e6 else p for p in args.p]
    os.makedirs(args.out, exist_ok=True)

    files = [r for r in (parse(p) for p in glob.glob(os.path.join(args.log_dir, "*.out")))
             if r is not None]
    by_meta = defaultdict(list)
    for r in files:
        by_meta[r["meta"]].append(r)

    live = None if args.all else running_ids()
    jobs = set(args.jobs) if args.jobs else None
    heads = [f for f in files if live is None or f["job"] in live]
    heads = [f for f in heads
             if (jobs is None or f["job"] in jobs)
             and (not args.mode or f["meta"][1] in args.mode)
             and (args.p is None or f["meta"][2] in args.p)]

    copied, skipped = set(), 0
    for h in heads:
        paths = [h["path"]] if args.no_chain else chain(h, by_meta)[2]
        for path in paths:
            dest = os.path.join(args.out, os.path.basename(path))
            if os.path.exists(dest) and not args.force:
                skipped += 1
                continue
            shutil.copy2(path, dest)
            copied.add(dest)
    extra = f" ({skipped} already present, kept)" if skipped else ""
    print(f"copied {len(copied)} log files from {len(heads)} runs into {args.out}{extra}")
    for path in sorted(copied):
        print("  " + os.path.basename(path))


if __name__ == "__main__":
    main()
