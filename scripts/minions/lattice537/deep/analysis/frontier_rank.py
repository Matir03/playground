"""Which static score ranks partial turns best? (2026-10-26: frontier starts by value alone lost 0.344 to qprp2.)

On saved deep trees' root lattices: for every expanded lattice node X with >= 2 kids that have turns (root children
with >= MINV visits) below them, each such kid's best searched turn value below it (shrink-to-own n0=1 max, root
mover's side). Pairwise concordance between kids (same parent, same variable or not) of that outcome with: the kid's
value (kid.v), its prior (logp), and value + b * logp for a few b; and how often each score's top kid is the kid with
the best outcome. Env: TREES, MINV (4), NTREES.
"""
import glob, os, sys, collections
import numpy as np

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
MINV = int(os.environ.get("MINV", 4))
PER = 10
BS = [0.0, 0.1, 0.3, 1.0, 3.0]
FIRST = int(os.environ.get("FIRST", 0))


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


conc = collections.defaultdict(lambda: [0.0, 0])
top = collections.defaultdict(list)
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
    sv = np.array([1 - v[c] for c in ks])
    # best searched turn value below each (var, choice) commitment set: index turns by commitment
    by = collections.defaultdict(list)
    for i, d in enumerate(tp):
        for a, b in d.items():
            by[(a, b)].append(i)
    for x in range(len(lat.nodes)):
        nd = lat.nodes[x]
        if nd["kind"] != 0 or not nd["expanded"]:
            continue
        xp = pairs(nd["mask"], nd["packed"])
        # turns below X
        if xp:
            cand = set(by.get(next(iter(xp.items())), []))
            below = [i for i in cand if all(tp[i].get(a) == b for a, b in xp.items())]
        else:
            below = list(range(len(ks)))
        if len(below) < 2:
            continue
        kd = lat.kids(x)
        rows = []
        for k in kd:
            if k["dead"]:
                continue
            bk = [i for i in below if tp[i].get(int(k["var"])) == int(k["choice"])]
            if bk:
                # outcome: the best turn below it, or (FIRST=1) the first found (not inflated by how many were)
                rows.append((float(k["v"]), float(k["logp"]), sv[min(bk)] if FIRST else sv[bk].max()))
        if len(rows) < 2:
            continue
        r = np.array(rows)
        y = r[:, 2]
        for b in BS:
            s = logit(r[:, 0]) + b * r[:, 1]
            for i in range(len(r)):
                for j in range(i + 1, len(r)):
                    if y[i] == y[j]:
                        continue
                    c = conc[b]
                    c[0] += 1.0 if (s[i] - s[j]) * (y[i] - y[j]) > 0 else (0.5 if s[i] == s[j] else 0.0)
                    c[1] += 1
            top[b].append(float(y[int(np.argmax(s))] == y.max()))
        s = r[:, 1]
        for i in range(len(r)):
            for j in range(i + 1, len(r)):
                if y[i] != y[j]:
                    c = conc["prior"]
                    c[0] += 1.0 if (s[i] - s[j]) * (y[i] - y[j]) > 0 else (0.5 if s[i] == s[j] else 0.0)
                    c[1] += 1
        top["prior"].append(float(y[int(np.argmax(s))] == y.max()))
print(f"{len(files)} trees; kid pairs under the same expanded lattice node, outcome = {'first' if FIRST else 'best'} searched turn below the kid")
for k in ["prior"] + BS:
    c = conc[k]
    lab = "prior alone" if k == "prior" else f"logit(v) + {k:g} logp"
    print(f"  {lab:22s} concordance {c[0] / max(c[1], 1):.3f} ({c[1]} pairs)  top kid is best {np.mean(top[k]):.3f} ({len(top[k])} nodes)")
