"""How much tier-2 work goes to transpositions (2026-10-25, user: identical units swapping destinations reach the same
position by different commitment sets). Root lattices of the saved trees: sinks reached (distinct complete commitment
sets) vs root turns (distinct positions: tier 1 merges by position); and the root turns' merged sink count."""
import glob, os, sys, numpy as np
sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as m
T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
rows = []
for p in sorted(glob.glob(T + "/pos_*.bin.zst")):
    if ".lat." in p:
        continue
    t = m.load(p)
    L = m.load_lattices(p.replace(".bin.zst", ".lat.bin.zst"))
    if 0 not in L or not t.kids[0]:
        continue
    lat = L[0]
    kind = lat.nodes["kind"]
    sinks = int((kind == 1).sum())
    # sinks with a value (reached by a descent, so tier 1 saw them) vs distinct root turns
    valued = int(((kind == 1) & ~np.isnan(lat.nodes["value"])).sum())
    rows.append((sinks, valued, len(t.kids[0]), int(lat.nodes["expanded"].sum())))
a = np.array(rows, float)
print(f"{len(a)} roots: sinks {a[:,0].mean():.0f}, sinks with a value {a[:,1].mean():.0f}, root turns {a[:,2].mean():.0f}, expanded nodes {a[:,3].mean():.0f}")
r = a[:, 2] / np.maximum(a[:, 1], 1)
print(f"root turns per valued sink: mean {r.mean():.3f}, median {np.median(r):.3f}, p10 {np.quantile(r, 0.1):.3f}, p90 {np.quantile(r, 0.9):.3f}")
print(f"valued sinks per root turn (1 = no transpositions): mean {(a[:,1] / np.maximum(a[:,2], 1)).mean():.2f}")
