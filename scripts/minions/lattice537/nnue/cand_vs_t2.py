"""NNUE candidate generation vs production tier 2 on the same positions (2026-10-31). A turn-compare JSONL on
deep/positions.bin with sq=1 logs (root turns in creation order, first GPU values) against the saved run32k tree of the
same position (root kids in birth order, each its own first value). Both valued by the same net (run the cheap player
on gen1356). Per k: mean best-of-first-k. Usage: cand_vs_t2.py tc.jsonl trees_dir"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt

K = [1, 4, 16, 64, 256, 1024, 2048]
R, T = {k: [] for k in K}, {k: [] for k in K}
n = 0
ev = wd = ru = 0
for l in open(sys.argv[1]):
    r = json.loads(l)
    a = r.get("a_log") or {}
    ev += a.get("nnue_evals", 0); wd += a.get("widens", 0); ru += a.get("reuses", 0)
    s = a.get("root_seq")
    p = f"{sys.argv[2]}/pos_{r['pos']:04d}.bin.zst"
    if not s or not os.path.exists(p):
        continue
    n += 1
    t = mt.load(p)
    ks = list(t.kids[0])
    ks = [ks[i] for i in np.argsort(t.nodes["found"][ks])]
    tv = np.array([1 - (t.terminal[c] if not np.isnan(t.terminal[c]) else t.log(c)[1][0]) for c in ks if len(t.log(c)[1]) or not np.isnan(t.terminal[c])])
    rv = np.array([g for g, _ in s if g is not None])
    for k in K:
        if len(rv) >= k: R[k].append(rv[:k].max())
        if len(tv) >= k: T[k].append(tv[:k].max())
print(f"{n} positions; NNUE evals per widening {ev / max(wd, 1):.0f}; reuse share {ru / max(wd, 1):.2f}")
print(f"{'k':>5s} {'NNUE best-of-k':>16s} {'tier-2 best-of-k':>17s}")
for k in K:
    f = lambda a: f"{np.mean(a):.3f} ({len(a)})" if a else "-"
    print(f"{k:5d} {f(R[k]):>16s} {f(T[k]):>17s}")
