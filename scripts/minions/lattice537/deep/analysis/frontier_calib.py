"""Calibrate the frontier model (2026-10-26; tier1.rs frontier_start, t1x fp/fsd): a partial turn X's completion is
assumed logit-normal around X's static value with sd fsd * sqrt(undecided share). On saved deep trees with their root
lattices: for every lattice node X with turns (root children with >= MINV visits) below it (sink keys include X's
key), the first turn found below X (what a widening from X yields) and the best one, in logits relative to X's own
value (root mover's side): their static (net) and searched (shrink-to-own n0=1 max at the tree's budget) values.
Binned by depth share (X's commitments / its first turn's). Env: TREES, MINV (4), NTREES.
"""
import glob, os, sys, collections
import numpy as np

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
MINV = int(os.environ.get("MINV", 4))
PER = 10


def logit(v):
    v = np.clip(v, 1e-4, 1 - 1e-4)
    return np.log(v / (1 - v))


def pairs(mask, packed):
    out = {}
    m = int(mask)
    for v in range(64):
        if m >> v & 1:
            out[v] = (int(packed[v // PER]) >> (6 * (v % PER))) & 63
    return out


B = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
acc = collections.defaultdict(lambda: collections.defaultdict(list))
for path in files:
    lp = path.replace(".bin.zst", ".lat.bin.zst")
    if not os.path.exists(lp):
        continue
    t = mt.load(path)
    L = mt.load_lattices(lp)
    if 0 not in L:
        continue
    lat = L[0]
    N = int(t.n_nodes)
    n = t.n.astype(np.int64)
    logs = [t.log(j) for j in range(N)]
    born = np.array([lg[0][0] if len(lg[0]) else 0 for lg in logs])
    own = np.array([lg[1][0] if len(lg[1]) else np.nan for lg in logs])
    v = own.copy()
    for j in range(N - 1, -1, -1):
        if not np.isnan(t.terminal[j]):
            v[j] = t.terminal[j]
        elif t.kids[j]:
            v[j] = max((n[c] * (1 - v[c]) + own[j]) / (n[c] + 1) for c in t.kids[j])
    sink = t.nodes["sink"]
    ks = [c for c in t.kids[0] if n[c] >= MINV and np.isnan(t.terminal[c])]
    if len(ks) < 8:
        continue
    ks.sort(key=lambda c: born[c])
    tp = [pairs(lat.nodes["mask"][sink[c]], lat.nodes["packed"][sink[c]]) for c in ks]
    tmask = np.array([int(lat.nodes["mask"][sink[c]]) for c in ks], dtype=np.uint64)
    # a lattice node's value is on its parents' kid entries (kid.v, as frontier_start reads it)
    kv = np.full(len(lat.nodes), np.nan)
    allk = lat._kids
    ok = allk["node"] != 0xFFFFFFFF
    kv[allk["node"][ok].astype(np.int64)] = allk["v"][ok]
    sv = np.array([1 - v[c] for c in ks])
    st = np.array([1 - own[c] for c in ks])
    for x in range(len(lat.nodes)):
        nd = lat.nodes[x]
        if nd["kind"] != 0 or not np.isfinite(kv[x]):
            continue
        xm = int(nd["mask"])
        if xm == 0:
            continue
        xp = pairs(xm, nd["packed"])
        sub = (tmask & np.uint64(xm)) == np.uint64(xm)
        idx = [i for i in np.nonzero(sub)[0] if all(tp[i].get(a) == b for a, b in xp.items())]
        if not idx:
            continue
        d = len(xp) / max(len(tp[idx[0]]), 1)
        b = np.digitize(d, B) - 1
        lx = logit(float(kv[x]))
        f = idx[0]  # turns are in discovery order
        a = acc[b]
        a["first searched"].append(logit(sv[f]) - lx)
        a["first static"].append(logit(st[f]) - lx)
        a["best searched"].append(logit(sv[idx].max()) - lx)
        a["turns below"].append(len(idx))
print(f"{len(files)} trees; lattice nodes with turns (>= {MINV} visits) below them; residual = logit(turn value) - logit(node value)")
print(f"{'depth share':12s} {'nodes':>6s} {'turns':>6s} | {'first static':>18s} | {'first searched':>18s} | {'best searched':>18s} | model sd at fsd=0.5")
for b in range(len(B) - 1):
    a = acc[b]
    if not a:
        continue
    f = lambda k: f"{np.mean(a[k]):+.2f} sd {np.std(a[k]):.2f}"
    mid = (B[b] + min(B[b + 1], 1.0)) / 2
    print(f"[{B[b]:.1f},{min(B[b + 1], 1.0):.1f})    {len(a['first static']):6d} {np.mean(a['turns below']):6.1f} | {f('first static'):>18s} | "
          f"{f('first searched'):>18s} | {f('best searched'):>18s} | {0.5 * np.sqrt(1 - mid):.2f}")
