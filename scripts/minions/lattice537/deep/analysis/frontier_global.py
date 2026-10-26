"""Across the whole frontier (2026-10-26): frontier starts compare kids of different parents, so which predictor ranks
lattice kids globally by their FIRST completion's searched value? On saved deep trees' root lattices, every kid
(var, choice) of an expanded lattice node P with a turn below it (root children with >= MINV visits, in discovery
order): outcome = the first such turn's searched value (shrink-to-own n0=1 max, root mover's side). Predictors:
  static      logit(kid.v) + the calibrated depth shift (tier1.rs frontier model)
  sib         mean logit of the searched values of the turns below P found before this kid's first (what tier 1
              had learned about P's completions; nan if none)
  sib_static  sib + (logit(kid.v) - mean logit(v) of P's other kids with turns)
  sibst       the same turns' mean logit STATIC value (what the lattice's sink returns know; tier-2 PUCT uses it)
Pairs of kids within a tree, sampled; concordance overall and among pairs where both have sib. Env: TREES, NTREES.
"""
import glob, os, sys, collections
import numpy as np

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
MINV = int(os.environ.get("MINV", 4))
PER = 10
rng = np.random.default_rng(0)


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


acc = collections.defaultdict(lambda: [0.0, 0])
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
    own = np.array([lg[1][0] if len(lg[1]) else np.nan for lg in logs])
    born = np.array([lg[0][0] if len(lg[0]) else 0 for lg in logs])
    v = own.copy()
    for j in range(N - 1, -1, -1):
        if not np.isnan(t.terminal[j]):
            v[j] = t.terminal[j]
        elif t.kids[j]:
            v[j] = max((n[c] * (1 - v[c]) + own[j]) / (n[c] + 1) for c in t.kids[j])
    sink = t.nodes["sink"]
    ks = sorted([c for c in t.kids[0] if n[c] >= MINV and np.isnan(t.terminal[c])], key=lambda c: born[c])
    if len(ks) < 8:
        continue
    tp = [pairs(lat.nodes["mask"][sink[c]], lat.nodes["packed"][sink[c]]) for c in ks]
    sv = logit(np.array([1 - v[c] for c in ks]))
    st = logit(np.array([1 - own[c] for c in ks]))
    total = np.mean([len(d) for d in tp])
    by = collections.defaultdict(set)
    for i, d in enumerate(tp):
        for a, b in d.items():
            by[(a, b)].add(i)
    rows = []  # (outcome, static, sib, sib_static)
    for x in range(len(lat.nodes)):
        nd = lat.nodes[x]
        if nd["kind"] != 0 or not nd["expanded"]:
            continue
        xp = pairs(nd["mask"], nd["packed"])
        if xp:
            it = iter(xp.items())
            cand = set(by.get(next(it), set()))
            for a_b in it:
                cand &= by.get(a_b, set())
            below = sorted(cand)
        else:
            below = list(range(len(ks)))
        if not below:
            continue
        d = (len(xp) + 1) / total
        shift = -0.31 - 0.43 * max(0.0, 1 - d / 0.4)
        kd = lat.kids(x)
        kids = []
        for k in kd:
            if k["dead"]:
                continue
            bk = [i for i in below if tp[i].get(int(k["var"])) == int(k["choice"])]
            if bk:
                kids.append((float(k["v"]), bk[0]))
        if not kids:
            continue
        mv = np.mean([logit(kv) for kv, _ in kids])
        for kv, f in kids:
            prev = [i for i in below if i < f]
            sib = np.mean(sv[prev]) if prev else np.nan
            rows.append((sv[f], logit(kv) + shift, sib, sib + (logit(kv) - mv) if prev else np.nan, np.mean(st[prev]) if prev else np.nan))
    r = np.array(rows)
    if len(r) < 4:
        continue
    m = min(200000, len(r) * 20)
    i, j = rng.integers(0, len(r), m), rng.integers(0, len(r), m)
    ok = r[i, 0] != r[j, 0]
    i, j = i[ok], j[ok]
    y = np.sign(r[i, 0] - r[j, 0])
    both = ~np.isnan(r[i, 2]) & ~np.isnan(r[j, 2])
    for name, col in (("static", 1), ("sib", 2), ("sib_static", 3), ("sibst", 4)):
        s = np.sign(r[i, col] - r[j, col])
        for sel, lab in ((np.ones(len(y), bool) if col == 1 else both, "all" if col == 1 else "both have sib"), (both, "both have sib")):
            a = acc[(name, lab)]
            good = (s[sel] == y[sel]).sum() + 0.5 * (s[sel] == 0).sum()
            a[0] += good
            a[1] += sel.sum()
print(f"{len(files)} trees; kid pairs within a tree across the whole lattice; outcome = first completion's searched value")
for (name, lab), (g, c) in sorted(acc.items()):
    print(f"  {name:11s} ({lab:14s}) concordance {g / max(c, 1):.3f}  ({c} pairs)")
