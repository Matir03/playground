"""Random walk-mode turns vs tier 2's turns (2026-10-30). rw-value's JSONL (per position: the net's values of distinct
random turns in the order found, root mover's side) against the saved run32k tree of the same position (root kids in
birth order, each its own first value). Per k: mean best-of-first-k value, and P(random best-of-k >= tier 2's
best-of-16). Usage: rw_quality.py value.jsonl trees_dir"""
import json, sys
import numpy as np
sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt

K = [1, 4, 16, 64, 256, 1024, 2048]
rows = [json.loads(l) for l in open(sys.argv[1])]
R, T, low = {k: [] for k in K}, {k: [] for k in K}, []
roots = []
for r in rows:
    import os
    p = f"{sys.argv[2]}/pos_{r['pos']:04d}.bin.zst"
    if not os.path.exists(p):
        continue
    t = mt.load(p)
    ks = list(t.kids[0])
    ks = [ks[i] for i in np.argsort(t.nodes["found"][ks])]
    tv = np.array([1 - (t.terminal[c] if not np.isnan(t.terminal[c]) else t.log(c)[1][0]) for c in ks if len(t.log(c)[1]) or not np.isnan(t.terminal[c])])
    rv = np.array(r["values"])
    roots.append((r["root"], float(t.log(0)[1][0])))
    low.append(np.mean(rv < 0.05))
    for k in K:
        if len(rv) >= k: R[k].append(rv[:k].max())
        if len(tv) >= k: T[k].append(tv[:k].max())
print(f"{len(rows)} positions; root value rw {np.mean([a for a, _ in roots]):.3f} vs tree {np.mean([b for _, b in roots]):.3f}; "
      f"random turns below 0.05: median share {np.median(low):.2f}")
print(f"{'k':>5s} {'random best-of-k':>17s} {'tier-2 best-of-k':>17s}")
for k in K:
    f = lambda a: f"{np.mean(a):.3f} ({len(a)})" if a else "-"
    print(f"{k:5d} {f(R[k]):>17s} {f(T[k]):>17s}")
