#!/usr/bin/env python3
"""Deep verdicts (verdict_pool.py + lattice-pick): each arm's pick's deep value = 1 - the judge's root value of the
post position, per checkpoint; mean over the disputed positions (arms differ somewhere), pairwise win rates.
  verdict_an.py OUT"""
import json, sys, itertools
import numpy as np
out = sys.argv[1]
ix = json.load(open(f"{out}/index.json"))
deep = {}
for l in open(f"{out}/posts.jsonl"):
    r = json.loads(l)
    deep[r["i"]] = [1.0 - c["root_q"] for c in r["checkpoints"]]
arms = ix["arms"]
rows = [r for r in ix["rows"] if not r["same"] and all(ix["post_index"][r["picks"][a]] in deep for a in arms)]
print(f"{len(ix['rows'])} common positions, {sum(r['same'] for r in ix['rows'])} all-agree, {len(rows)} disputed and judged")
ncp = len(next(iter(deep.values())))
for k in range(ncp):
    V = np.array([[deep[ix["post_index"][r["picks"][a]]][k] for a in arms] for r in rows])
    best = V.max(axis=1, keepdims=True)
    print(f"checkpoint {k}: " + "  ".join(f"{a} {V[:, j].mean():.3f} (regret {(best[:, 0] - V[:, j]).mean():.3f})" for j, a in enumerate(arms)))
    for (i, a), (j, b) in itertools.combinations(enumerate(arms), 2):
        d = V[:, i] - V[:, j]; nz = d[np.abs(d) > 1e-9]
        print(f"   {a} - {b}: {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f}; differ at {len(nz)}, {a} better at {(nz > 0).mean() if len(nz) else 0:.2f}")
