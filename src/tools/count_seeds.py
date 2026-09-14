"""
Count run records per seed (and per mode), to see which seeds are complete
while a char array is still running.

    python -m src.tools.count_seeds runs
    python -m src.tools.count_seeds runs --arch nanogpt
    python -m src.tools.count_seeds runs --arch nanogpt --expected 145
"""

import argparse
import glob
import os
import re
from collections import defaultdict

P_RE = re.compile(r"^p[\d.]")
SEED_RE = re.compile(r"^s\d+$")


def parse(path):
    stem = os.path.basename(path)[:-5]          # drop .json
    parts = stem.split("_")
    if len(parts) < 4:
        return None
    arch = parts[0]
    p_idx = next((i for i, t in enumerate(parts) if P_RE.match(t)), None)
    if p_idx is None or p_idx < 2 or not SEED_RE.match(parts[-1]):
        return None
    return arch, "_".join(parts[1:p_idx]), parts[-1][1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="runs")
    ap.add_argument("--arch", default=None)
    ap.add_argument("--expected", type=int, default=None,
                    help="expected records per seed; flags incomplete seeds")
    args = ap.parse_args()

    per_seed = defaultdict(lambda: defaultdict(int))
    for f in glob.glob(os.path.join(args.dir, "*.json")):
        r = parse(f)
        if r is None:
            continue
        arch, mode, seed = r
        if args.arch and arch != args.arch:
            continue
        per_seed[seed][mode] += 1

    if not per_seed:
        raise SystemExit(f"no records found in {args.dir}")

    modes = sorted({m for c in per_seed.values() for m in c})
    seeds = sorted(per_seed, key=lambda s: (len(s), s))
    w = max(len(s) for s in seeds)
    head = f"{'seed':>{w}} " + " ".join(f"{m:>10}" for m in modes) + f" {'total':>6}"
    print(f"{args.dir}" + (f" [{args.arch}]" if args.arch else ""))
    print(head)
    print("-" * len(head))
    for s in seeds:
        c = per_seed[s]
        total = sum(c.values())
        line = f"{s:>{w}} " + " ".join(f"{c.get(m, 0):>10}" for m in modes) + f" {total:>6}"
        if args.expected:
            line += "  ok" if total >= args.expected else f"  faltan {args.expected - total}"
        print(line)


if __name__ == "__main__":
    main()
