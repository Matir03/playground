#!/usr/bin/env python3
"""Compare steps-match game logs ignoring timings: same positions every turn, same search statistics (2026-11-09, ev163)."""
import json, sys

def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in ('prep_by', 'prep_hist')
                and not any(t in k.lower() for t in ('sec', 'ms', 'time', 'wall', 'rate', '_s', 'per_s', 'prof', 'clock'))}
    # [count, ns] pairs (lat_by, prep_hist, prep_cells): compare the counts only; prep_by is ns per node fate
    if isinstance(x, list) and x and all(isinstance(v, list) and len(v) == 2 for v in x):
        return [v[0] for v in x]
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x

def load(f):
    return [json.loads(l) for l in open(f)]

base = load(sys.argv[1])
for f in sys.argv[2:]:
    other = load(f)
    msg = []
    for g, (a, b) in enumerate(zip(base, other)):
        ta, tb = a['turns'], b['turns']
        pos = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x['pos'] != y['pos']), None)
        srch = next((i for i, (x, y) in enumerate(zip(ta, tb)) if strip(x.get('search')) != strip(y.get('search'))), None)
        msg.append(f"game {g}: turns {len(ta)}/{len(tb)} first pos diff {pos} first search-stat diff {srch}")
    print(f, '|', '; '.join(msg))
