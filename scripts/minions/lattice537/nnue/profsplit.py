"""Per-search CPU split of single-game lattice time (2026-11-08): diffs of the process-wide lattice timers (t1.prof_totals:
prepare, stats, child, bridge) between consecutive searches of one game. Needs --threads 1 (one search at a time).
Usage: profsplit.py log.jsonl"""
import json, sys
import numpy as np
names = ["prepare", "stats", "child", "bridge"]
rows = []
for l in open(sys.argv[1]):
    g = json.loads(l)
    prev = None
    for t in g["turns"]:
        se = t.get("search") or {}
        t1 = se.get("t1") or {}
        pt = t1.get("prof_totals")
        if pt is None:
            continue
        if prev is not None:
            d = [a - b for a, b in zip(pt, prev)]
            rows.append([se["secs"], t1.get("advance_secs", 0), t1.get("lat_secs", 0), t1.get("eval_secs", 0), t1.get("nodes", 0)] + d[:4])
        prev = pt
r = np.array(rows)
cols = ["secs", "advance", "lat", "eval", "nodes"] + names
m = r.mean(axis=0)
print(f"searches {len(r)}: " + " ".join(f"{c} {v:.3f}" for c, v in zip(cols, m)))
print(f"share of lattice time (lat): prepare {m[5] / m[2]:.2f} stats {m[6] / m[2]:.2f} child {m[7] / m[2]:.2f}; of search secs: lat {m[2] / m[0]:.2f} prepare {m[5] / m[0]:.2f}")
