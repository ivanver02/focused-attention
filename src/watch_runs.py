"""
Live status of in-flight runs, parsed straight from the Slurm logs.

    python src/watch_runs.py                 # only jobs still in squeue
    python src/watch_runs.py --include-finished
    python src/watch_runs.py --watch 60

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
import re
import subprocess
import time

RUN_RE = re.compile(r"run:\s*model=(\S+)\s+mode=(\S+)\s+p=(\S+)\s+fold=(\d+)\s+seed=(\d+)")
HDR_RE = re.compile(r"max_steps=(\d+)\s+eff_batch_tokens=(\d+)")
STEP_RE = re.compile(r"^step (\d+)/\d+ val ([0-9.]+|nan|inf) "
                     r"gradnorm ([0-9.]+|nan|inf) ([\d,]+) tok/s")
RESUME_RE = re.compile(r"\[resume\] \S+ from step (\d+)/")
CKPT_RE = re.compile(r"\[(?:ckpt|walltime)\][^\n]*?(\d+)/\d+")
JOB_RE = re.compile(r"\.(\d+)(?:_\d+)?\.out$")
SPIKE = 100.0


def to_float(s):
    return {"nan": float("nan"), "inf": float("inf")}.get(s, float(s))


def plabel(p):
    return "inf" if p == float("inf") else f"{p:g}"


def running_ids(squeue_args=None):
    cmds = [squeue_args] if squeue_args else [
        ["squeue", "-p", "gpu_partition"],
        ["squeue"],
        ["squeue", "-h", "-o", "%i", "-p", "gpu_partition"],
        ["squeue", "-h", "-o", "%i"],
    ]
    for cmd in cmds:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            continue
        if out.returncode != 0:
            continue
        ids = set()
        for line in out.stdout.splitlines():
            fields = line.split()
            if fields and re.fullmatch(r"\d+(?:_\d+)?", fields[0]):
                ids.add(fields[0].split("_")[0])
        if ids:
            return ids
    return None


def parse(path):
    meta, budget, rows = None, (0, 131072), []
    resume_from, ckpt_step = None, None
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
            m = RESUME_RE.search(line)
            if m:
                resume_from = int(m.group(1))
            m = CKPT_RE.search(line)
            if m:
                ckpt_step = max(ckpt_step or 0, int(m.group(1)))
            m = STEP_RE.match(line)
            if m:
                rows.append((int(m.group(1)), to_float(m.group(2)), to_float(m.group(3)),
                             float(m.group(4).replace(",", ""))))
    if not meta or not rows:
        return None
    m = JOB_RE.search(path)
    return dict(path=path, meta=meta, budget=budget, rows=rows,
                resume_from=resume_from, ckpt_step=ckpt_step,
                last_step=rows[-1][0], job=m.group(1) if m else "?",
                mtime=os.path.getmtime(path))


def chain(rec, by_meta):
    linked, seen = [rec], {rec["path"]}
    cur = rec
    while cur["resume_from"] is not None:
        want = cur["resume_from"]
        cands = [f for f in by_meta[cur["meta"]]
                 if f["path"] not in seen
                 and (f["ckpt_step"] == want or f["last_step"] == want)]
        if not cands:
            break
        cands.sort(key=lambda f: (f["ckpt_step"] == want, f["mtime"], f["last_step"]))
        cur = cands[-1]
        linked.append(cur)
        seen.add(cur["path"])
    merged = {}
    for f in linked:
        for row in f["rows"]:
            merged[row[0]] = row
    return [merged[s] for s in sorted(merged)], len(linked), [f["path"] for f in linked]


def summarize(rec, rows, chunks):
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
    max_steps, eff = rec["budget"]
    step, toks = rows[-1][0], rows[-1][3]
    remaining = (max_steps - step) * eff if max_steps > 0 else 0
    eta_h = remaining / toks / 3600 if toks > 0 and remaining > 0 else float("nan")
    return dict(job=rec["job"], model=rec["meta"][0], mode=rec["meta"][1],
                p=rec["meta"][2], step=step, chunks=chunks,
                val=vals[-1], best=best, gn=gns[-1],
                gnmax=max(recent) if recent else float("nan"), eta_h=eta_h,
                gbtok=step * eff / 1e9, flag=",".join(flags))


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
