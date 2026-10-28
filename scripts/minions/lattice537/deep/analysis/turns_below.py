"""Why t2like records are mostly fates (2026-10-27, user): distinct turns found below each expanded root-lattice node, by
stage (t2phase.py's classifier), on saved 16k-visit deep trees: a node becomes a t2like record only with >= 400 below.
Env: TREES, NTREES."""
import glob, os, sys, collections
import numpy as np
sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as m

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
NONE = 0xFFFFFFFF
PER = 10


def pairs(mask, packed):
    out = {}
    for v in range(64):
        if int(mask) >> v & 1:
            out[v] = (int(packed[v // PER]) >> (6 * (v % PER))) & 63
    return out


pc = lambda x: bin(int(x)).count("1")
below = collections.defaultdict(list)
for p in files:
    t = m.load(p)
    L = m.load_lattices(p.replace(".bin.zst", ".lat.bin.zst"))
    if 0 not in L:
        continue
    lat = L[0]
    ks = list(t.kids[0])
    pre0, pre1 = t.nodes["pre0"], t.nodes["pre1"]
    masks = lat.nodes["mask"]
    f_m = [int(masks[pre0[c]]) for c in ks if pre0[c] != NONE]
    fm_m = [int(masks[pre1[c]]) for c in ks if pre1[c] != NONE]
    if not f_m or not fm_m:
        continue
    F = collections.Counter(f_m).most_common(1)[0][0]
    FM = collections.Counter(fm_m).most_common(1)[0][0]
    nf = pc(F)

    def stage(mask):
        mask = int(mask)
        if (mask | F) == F and mask != F:
            return "fates"
        if (mask | FM) == FM and mask != FM:
            return "moves" if (mask & F) == F or nf == 0 else "fates"
        return "spawns"
    sink = t.nodes["sink"]
    tp = [pairs(lat.nodes["mask"][sink[c]], lat.nodes["packed"][sink[c]]) for c in ks]
    for j in np.nonzero(lat.nodes["expanded"])[0]:
        nd = lat.nodes[j]
        if nd["kind"] != 0:
            continue
        xp = pairs(nd["mask"], nd["packed"])
        cnt = sum(1 for d in tp if all(d.get(a) == b for a, b in xp.items()))
        below[stage(nd["mask"])].append(cnt)
print(f"{len(files)} trees (16k visits); distinct turns below each expanded root-lattice node, by stage")
for s in ("fates", "moves", "spawns"):
    a = np.array(below[s])
    if len(a):
        print(f"  {s:6s} nodes {len(a):6d}  median {np.median(a):5.0f}  p90 {np.percentile(a, 90):6.0f}  max {a.max():5d}  "
              f">=400 {np.mean(a >= 400):.3f}  >=100 {np.mean(a >= 100):.3f}  >=16 {np.mean(a >= 16):.3f}  >=4 {np.mean(a >= 4):.3f}")
