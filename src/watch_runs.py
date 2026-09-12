"""
Live status of in-flight runs, parsed straight from the Slurm logs.

    python src/watch_runs.py                 # logs/ touched in the last 2 h
    python src/watch_runs.py --since-min 0   # every log ever written
    python src/watch_runs.py --mode std      # only the std family
    python src/watch_runs.py --watch 60      # refresh every minute

Only the gpt2 trainer prints a per-step line, so it lists one row per live log
file (job id included, since the LR is not echoed to the log). The char-level
array writes nothing per step and is better followed with squeue.
"""

import argparse
import glob
import math
import os
import re
import time

RUN_RE = re.compile(r"run:\s*model=(\S+)\s+mode=(\S+)\s+p=(\S+)\s+fold=(\d+)\s+seed=(\d+)")
HDR_RE = re.compile(r"max_steps=(\d+)\s+eff_batch_tokens=(\d+)")
STEP_RE = re.compile(r"^step (\d+)/\d+ val ([0-9.]+|nan|inf) "
                     r"gradnorm ([0-9.]+|nan|inf) ([\d,]+) tok/s")
JOB_RE = re.compile(r"\.(\d+)\.out$")
SPIKE = 100.0


def to_float(s):
    return {"nan": float("nan"), "inf": float("inf")}.get(s, float(s))


def plabel(p):
    return "inf" if p == float("inf") else f"{p:g}"


def parse(path):
    meta, budget, rows = None, (0, 131072), []
    with open(path, errors="ignore") as f:
        for line in f:
            if meta is None:
                m = RUN_RE.search(line)
                if m:
                    p = float(m.group(3))
                    meta = (m.group(1), m.group(2),
                            float("inf") if p >= 1e6 else p,
                            int(m.group(4)), int(m.group(5)))
            m = HDR_RE.search(line)
            if m:
                budget = (int(m.group(1)), int(m.group(2)))
            m = STEP_RE.match(line)
            if m:
                rows.append((int(m.group(1)), to_float(m.group(2)), to_float(m.group(3))))
    return meta, budget, rows


def summarize(path):
    meta, (max_steps, eff), rows = parse(path)
    if not meta or not rows:
        return None
    job = (JOB_RE.search(path) or [None, "?"])[1]
    vals = [r[1] for r in rows]
    gns = [r[2] for r in rows]
    finite_vals = [v for v in vals if math.isfinite(v)]
    finite_gns = [g for g in gns if math.isfinite(g)]
    best = min(finite_vals) if finite_vals else float("nan")
    recent = finite_gns[-5:]
    spikes = sum(1 for g in finite_gns if g > SPIKE)
    flags = []
    if len(finite_vals) != len(vals) or len(finite_gns) != len(gns):
        flags.append("NONFIN")
    if recent and max(recent) > SPIKE:
        flags.append("SPIKE")
    elif spikes:
        flags.append(f"spikes={spikes}")
    if not flags:
        flags.append("ok")
    return dict(job=job, model=meta[0], mode=meta[1], p=meta[2],
                step=rows[-1][0], max_steps=max_steps or rows[-1][0], n=len(rows),
                val=vals[-1], best=best, gn=gns[-1],
                gnmax=max(recent) if recent else float("nan"),
                gbtok=rows[-1][0] * eff / 1e9, flag=",".join(flags))


def fmt(rec):
    return (f"{rec['job']:>8} {rec['model']:>10} {rec['mode']:>9} {plabel(rec['p']):>4} "
            f"{rec['step']:>7} {rec['gbtok']:>6.2f} {rec['val']:>8.4f} {rec['best']:>8.4f} "
            f"{rec['val'] - rec['best']:>+7.4f} {rec['gn']:>9.2f} {rec['gnmax']:>9.2f}  "
            f"{rec['flag']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir", nargs="?", default="logs")
    ap.add_argument("--since-min", type=float, default=120,
                    help="only logs written in the last N minutes (0 = all)")
    ap.add_argument("--mode", default=None, help="restrict to one mode")
    ap.add_argument("--p", type=float, default=None, help="restrict to one p")
    ap.add_argument("--watch", type=float, default=0,
                    help="refresh every N seconds instead of printing once")
    args = ap.parse_args()

    header = (f"{'job':>8} {'model':>10} {'mode':>9} {'p':>4} "
              f"{'step':>7} {'tokens':>6} {'val':>8} {'best':>8} "
              f"{'dVal':>7} {'gn':>9} {'gnMax':>9}  flag")
    while True:
        now = time.time()
        recs = []
        for path in glob.glob(os.path.join(args.log_dir, "*.out")):
            if args.since_min > 0 and now - os.path.getmtime(path) > args.since_min * 60:
                continue
            rec = summarize(path)
            if rec is None:
                continue
            if args.mode and rec["mode"] != args.mode:
                continue
            if args.p is not None and rec["p"] != args.p:
                continue
            recs.append(rec)
        recs.sort(key=lambda r: (r["mode"], r["p"], r["step"]))
        if args.watch:
            os.system("cls" if os.name == "nt" else "clear")
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  ({len(recs)} live runs)")
        print(header)
        print("-" * len(header))
        for rec in recs:
            print(fmt(rec))
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
