"""Canonical-order turn prior on saved deep trees (2026-11-03, user's t1-prior idea; tier 2 = qprp2 unchanged).
The random-order walk spreads mass over orderings the lattice never expands (t1prior.py: 99.7% unvisited). Here a
turn's prior is the product of tier 2's conditionals along ONE path: variables in ascending index (the steps order).
Per tree: how many root children have that path fully expanded, the mass they cover (generated) vs mass left at
unexpanded nodes / unexpanded kid slots (unvisited) vs dead; and the prior's concordance with deep value.
Env: TREES, NTREES, MINV.
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt
T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/run32k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
MINV = int(os.environ.get("MINV", 4))
NONE = 0xFFFFFFFF
PER = 10


def choices(mask, packed):
    out = {}
    m = int(mask)
    for v in range(64):
        if m >> v & 1:
            out[v] = (int(packed[v // PER]) >> (6 * (v % PER))) & 63
    return out


cov, gen, unv, dead, conc, npairs = [], [], [], [], 0.0, 0
for path in files:
    lp = path.replace(".bin.zst", ".lat.bin.zst")
    if not os.path.exists(lp):
        continue
    t = mt.load(path); L = mt.load_lattices(lp)
    if 0 not in L:
        continue
    lat = L[0]
    m = len(lat.nodes)
    # canonical mass flow: at each expanded node only its smallest-index variable's kids carry mass
    P = np.zeros(m); P[0] = 1.0
    order = np.argsort(np.array([bin(int(x)).count("1") for x in lat.nodes["mask"]]), kind="stable")
    u = d = 0.0
    for j in order:
        if P[j] == 0:
            continue
        k = lat.kids(j)
        kind = lat.nodes["kind"][j]
        if kind == 1:
            continue
        if kind == 2:
            d += P[j]; continue
        if not lat.nodes["expanded"][j] or len(k) == 0:
            u += P[j]; continue
        v0 = int(k["var"].min())
        sel = k[k["var"] == v0]
        for dd, lpv, c in zip(sel["dead"], sel["logp"], sel["node"]):
            f = P[j] * np.exp(lpv)
            if dd:
                d += f
            elif c == NONE:
                u += f
            else:
                P[c] += f
    sink = t.nodes["sink"]
    kids = list(t.kids[0])
    pk = np.array([P[sink[c]] for c in kids])
    cov.append(np.mean(pk > 0)); gen.append(pk.sum()); unv.append(u); dead.append(d)
    n = t.n.astype(np.int64)
    logs = [t.log(j) for j in range(int(t.n_nodes))]
    own = np.array([lg[1][0] if len(lg[1]) else np.nan for lg in logs])
    v = own.copy()
    for j in range(int(t.n_nodes) - 1, -1, -1):
        if not np.isnan(t.terminal[j]):
            v[j] = t.terminal[j]
        elif t.kids[j]:
            v[j] = max((n[c] * (1 - v[c]) + own[j]) / (n[c] + 1) for c in t.kids[j])
    ks = [i for i, c in enumerate(kids) if n[c] >= MINV and pk[i] > 0]
    val = np.array([1 - v[kids[i]] for i in ks]); pr = np.log(pk[ks])
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)):
            if val[a] != val[b]:
                npairs += 1
                conc += 1.0 if (pr[a] - pr[b]) * (val[a] - val[b]) > 0 else 0.0
print(f"{len(cov)} trees: root children with a canonical path {np.mean(cov):.3f}; mass generated {np.mean(gen):.3f} "
      f"(median {np.median(gen):.3f}), unvisited {np.mean(unv):.3f}, dead {np.mean(dead):.3f}; "
      f"concordance with deep value {conc/max(npairs,1):.3f} ({npairs} pairs)")
