#!/usr/bin/env python3
"""Are disagreeing top turns near-duplicates? (2026-11-14). Usage: near_dups.py <run1> <run2>. From LATGEN_ROOT_DUMP
files with positions of children with >= 3 visits: for each root found by both runs, the number of board cells
(7x7: 49 cell bytes + 49 unit-state bytes) where run 1's top turn's position differs from the nearest
well-visited turn of run 2, and, for scale, from run 1's own second turn."""
import glob, sys, statistics as st
N = 49

def load(d):
    out = {}
    for f in glob.glob(f"{d}/rootdump/w*.txt"):
        for line in open(f):
            p = line.split()
            if len(p) < 3 or p[0] in out:
                continue
            kids = []
            for x in p[1:]:
                q = x.split(":")
                kids.append((int(q[1]), q[0], bytes.fromhex(q[2]) if len(q) > 2 else None))
            kids.sort(key=lambda k: -k[0])
            out[p[0]] = kids
    return out

def dist(a, b):
    cells = sum(a[i] != b[i] for i in range(N))
    units = sum(a[N + i] != b[N + i] and a[i] == b[i] for i in range(N))
    money = a[2 * N:2 * N + 4] != b[2 * N:2 * N + 4]
    return cells, units, money

a, b = load(sys.argv[1]), load(sys.argv[2])
near, own = [], []
for k in a:
    if k not in b or not a[k] or a[k][0][2] is None:
        continue
    top = a[k][0][2]
    cand = [x[2] for x in b[k] if x[2] is not None]
    if not cand:
        continue
    near.append(min((dist(top, c) for c in cand), key=lambda d: (d[0], d[1])))
    if len(a[k]) > 1 and a[k][1][2] is not None:
        own.append(dist(top, a[k][1][2]))
def show(name, ds):
    c = [d[0] for d in ds]
    print(f"{name}: n {len(ds)}; cells differing median {st.median(c)}, mean {st.mean(c):.2f}; identical {sum(x == 0 for x in c) / len(c):.3f}, "
          f"<=1 cell {sum(x <= 1 for x in c) / len(c):.3f}, <=2 {sum(x <= 2 for x in c) / len(c):.3f}, <=4 {sum(x <= 4 for x in c) / len(c):.3f}; "
          f"money differs {sum(d[2] for d in ds) / len(ds):.3f}")
show("run 1's top vs nearest well-visited turn of run 2", near)
show("run 1's top vs run 1's second", own)
