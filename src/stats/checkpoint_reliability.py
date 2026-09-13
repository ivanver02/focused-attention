"""
How predictive is a mid-training checkpoint?

Projects the token budget the live runs will have in H hours (from their own
tok/s), then evaluates every finished run at that budget T: best-so-far at T
against the final best, per seed and per config. Also checks whether the config
ranking at T matches the final one.

    python -m src.stats.checkpoint_reliability --records runs_gpt2_10B_EqualStart \
        --logs logs --horizon-h 11 --mode qk
    python -m src.stats.checkpoint_reliability --records runs_gpt2_10B_EqualStart --at-tokens 6
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from src.common.logs import parse, chain, running_ids, plabel, norm_p


def load_records(dirs, modes, ps):
    by = defaultdict(dict)
    for d in dirs:
        pats = glob.glob(d) if any(c in d for c in "*?[") else [d]
        for base in pats:
            for f in glob.glob(os.path.join(base, "*.json")):
                try:
                    with open(f) as fh:
                        r = json.load(fh)
                except (OSError, ValueError):
                    continue
                vh = r.get("val_history") or []
                if not vh:
                    continue
                mode, p = r.get("mode"), norm_p(r.get("p"))
                if modes and mode not in modes:
                    continue
                if ps is not None and p not in ps:
                    continue
                eff = r["total_tokens"] / r["max_steps"] if r.get("max_steps") else 131072
                x = np.array([h.get("step", h.get("iter", 0)) for h in vh]) * eff / 1e9
                y = np.array([h["val_loss"] for h in vh])
                by[(os.path.basename(base), mode, p)][r.get("seed", 0)] = (x, y)
    return by


def live_budgets(log_dir, modes, ps):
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
    for h, rows, _, _ in chains:
        if h["path"] in covered:
            continue
        mode, p = h["meta"][1], h["meta"][2]
        if modes and mode not in modes:
            continue
        if ps is not None and p not in ps:
            continue
        max_steps, eff = h["budget"]
        out.append(dict(job=h["job"], mode=mode, p=p, seed=h["meta"][4],
                        tokB=rows[-1][0] * eff / 1e9,
                        totalB=max_steps * eff / 1e9,
                        rate=rows[-1][3] if len(rows[-1]) > 3 else 0.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="*", default=None)
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--horizon-h", type=float, default=11.0)
    ap.add_argument("--at-tokens", type=float, default=None)
    ap.add_argument("--mode", action="append", default=None)
    ap.add_argument("--p", type=float, nargs="*", default=None)
    ap.add_argument("--baseline", type=float, default=2.0,
                    help="base p for the between-p gap analysis (default 2)")
    args = ap.parse_args()
    if args.p is not None:
        args.p = [float("inf") if p >= 1e6 else p for p in args.p]

    if args.at_tokens is not None:
        T = args.at_tokens
        print(f"T = {T:.2f}B (given)")
    else:
        lives = live_budgets(args.logs, args.mode, args.p)
        print(f"=== projection at +{args.horizon_h:.1f}h (per live run) ===")
        print(f"{'job':>8} {'mode':>11} {'p':>4} {'seed':>4} {'now':>7} "
              f"{'tok/s':>9} {'proj':>7} {'cap':>6}")
        projs = []
        for l in sorted(lives, key=lambda x: (x["mode"], x["p"], x["seed"])):
            raw = l["tokB"] + args.horizon_h * 3600 * l["rate"] / 1e9
            capped = raw >= l["totalB"]
            at = min(raw, l["totalB"])
            if not capped:
                projs.append(at)
            print(f"{l['job']:>8} {l['mode']:>11} {plabel(l['p']):>4} {l['seed']:>4} "
                  f"{l['tokB']:>6.2f}B {l['rate']:>9,.0f} {at:>6.2f}B {l['totalB']:>5.1f}B"
                  f"{'  (finishes earlier)' if capped else ''}")
        T = float(np.median(projs)) if projs else float("nan")
        print(f"\nT (median of the runs still alive at +{args.horizon_h:.1f}h) = {T:.2f}B")

    recs = load_records(args.records or [], args.mode, args.p)
    if not recs:
        raise SystemExit("no records match those filters")

    print(f"\n=== finished, evaluated at T={T:.2f}B "
          f"(best@T = min up to T) ===")
    print(f"{'dir':>18} {'mode':>5} {'p':>4} {'seed':>4} {'best@T':>8} {'final':>8} {'drop':>8}")
    rows, agg = [], defaultdict(list)
    for key in sorted(recs):
        dname, mode, p = key
        for seed in sorted(recs[key]):
            x, y = recs[key][seed]
            m = x <= T + 1e-6
            bt = float(y[m].min()) if m.any() else float("nan")
            fin = float(y.min())
            rows.append((dname, mode, p, seed, bt, fin))
            agg[key].append((bt, fin))
            print(f"{dname:>18} {mode:>5} {plabel(p):>4} {seed:>4} {bt:>8.4f} "
                  f"{fin:>8.4f} {fin - bt:>+8.4f}")

    print(f"\n{'dir':>18} {'mode':>5} {'p':>4} {'n':>3} {'best@T':>10} {'final':>10} "
          f"{'drop':>9} {'spread':>7}")
    for key in sorted(agg):
        a = np.array(agg[key])
        d = a[:, 1] - a[:, 0]
        print(f"{key[0]:>18} {key[1]:>5} {plabel(key[2]):>4} {len(a):>3} "
              f"{a[:,0].mean():>10.4f} {a[:,1].mean():>10.4f} {d.mean():>+9.4f} "
              f"{d.std(ddof=1) if len(d)>1 else 0:>7.4f}")

    order_t = sorted(agg, key=lambda k: np.mean([a for a, _ in agg[k]]))
    order_f = sorted(agg, key=lambda k: np.mean([b for _, b in agg[k]]))
    lbl = lambda k: f"{k[0]}/{k[1]}/p{plabel(k[2])}"
    print(f"\nranking at T: {[lbl(k) for k in order_t]}")
    print(f"ranking at end: {[lbl(k) for k in order_f]}")
    print("  -> " + ("matches" if order_t == order_f else "DIFFERS"))
    if len(rows) > 2:
        bt = np.array([r[4] for r in rows])
        fin = np.array([r[5] for r in rows])
        r = float(np.corrcoef(bt, fin)[0, 1]) if bt.std() > 0 and fin.std() > 0 else float("nan")
        print(f"correlation best@T vs final (all runs): r={r:.3f}")
        print(f"mean drop = {(fin - bt).mean():+.4f} (how much it still falls from T to the end)")

    base = float("inf") if args.baseline >= 1e6 else args.baseline
    mt, mf, mn = defaultdict(list), defaultdict(list), defaultdict(int)
    for (dname, mode, p), v in agg.items():
        mt[(mode, p)].append(np.mean([a for a, _ in v]))
        mf[(mode, p)].append(np.mean([b for _, b in v]))
        mn[(mode, p)] += len(v)
    mt = {k: float(np.mean(v)) for k, v in mt.items()}
    mf = {k: float(np.mean(v)) for k, v in mf.items()}

    print(f"\n=== gaps between p within each mode vs p={plabel(base)} "
          f"(gap = p - base; + = worse than base) ===")
    head = (f"{'mode':>5} {'p':>4} {'n':>3} {'gap@T':>9} {'gap_final':>10} "
            f"{'dif':>8}")
    print(head)
    print("-" * len(head))
    for key in sorted(mt):
        mode, p = key
        if p == base or (mode, base) not in mt:
            continue
        gT = mt[key] - mt[(mode, base)]
        gF = mf[key] - mf[(mode, base)]
        print(f"{mode:>5} {plabel(p):>4} {mn[key]:>3} {gT:>+9.4f} {gF:>+10.4f} "
              f"{gF - gT:>+8.4f}")


if __name__ == "__main__":
    main()
