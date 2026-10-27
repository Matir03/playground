"""Tier-2 prior targets by source (2026-10-26: one large-tree round broke the tier-2 prior; t2 prior train loss 0.08 vs
0.62 on control data). Per data dir and subdir (t2, t2h, t2b): records, kids/record, visits n, the share of records
whose prior target is degenerate (every cell with visits has one visited kid), mean per-cell target entropy (nats, cells
with visits), share of kids with a value target. Usage: t2stats.py DATADIR [DATADIR...]"""
import os, sys
import numpy as np
sys.path.insert(0, "python")
import minions_lattice_learner as L

for d in sys.argv[1:]:
    for sub in ("t2", "t2h", "t2b", "t2m"):
        if not os.path.isdir(os.path.join(d, sub)):
            continue
        r, k = L.load_t2([d], sub=sub)
        nk = r["kids"].astype(np.int64)
        rec = np.repeat(np.arange(len(r)), nk)
        key = rec * 256 + k["cell"].astype(np.int64)
        u, inv = np.unique(key, return_inverse=True)
        tot = np.bincount(inv, weights=k["n"])
        p = np.where(tot[inv] > 0, k["n"] / np.maximum(tot[inv], 1e-9), 0)
        h = np.bincount(inv, weights=np.where(p > 0, -p * np.log(np.maximum(p, 1e-12)), 0))
        visited = np.bincount(inv, weights=(k["n"] > 0).astype(float))
        cell_rec = u // 256
        live = tot > 0
        deg_cell = live & (visited <= 1)
        # a record is degenerate when all its live cells are
        nlive = np.bincount(cell_rec[live], minlength=len(r))
        ndeg = np.bincount(cell_rec[deg_cell], minlength=len(r))
        deg = (nlive > 0) & (ndeg == nlive)
        cells_per = nlive[nlive > 0].mean()
        print(f"{os.path.basename(d):6s} {sub:4s} records {len(r):8d}  kids/rec {nk.mean():5.1f}  live cells/rec {cells_per:4.1f}  "
              f"rec n median {np.median(r['n']):6.0f}  degenerate records {deg.mean():.3f}  cell entropy {h[live].mean():.3f} "
              f"(visited kids/cell {visited[live].mean():.2f})  kid value targets {(k['q'] >= 0).mean():.3f}  stage mix {np.bincount(r['stage'], minlength=4) / len(r)}")
