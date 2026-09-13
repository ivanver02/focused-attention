"""
Shared parsing of the Slurm logs: run metadata, per-step rows, requeue
stitching and the live-job lookup. Used by the monitor, stats and figures code.
"""

import math
import os
import re
import subprocess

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


def norm_p(p):
    try:
        return float("inf") if float(p) >= 1e6 else float(p)
    except (TypeError, ValueError):
        return float("nan")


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
