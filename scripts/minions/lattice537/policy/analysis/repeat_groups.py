#!/usr/bin/env python3
"""Repeatability of tier-1 root visit distributions (the energy target), 2026-11-14.

Usage: repeat_groups.py <run1 dir> <run2 dir>. Root energy groups (t1e/) of two self-play runs from the same
positions are matched by the root record's features; children by their declaration features. Reports how often
the two searches' most-visited turns agree, run 2's mass on run 1's top turn, top-10 overlap, and the
total-variation similarity of the visit shares -- with and without each child's first visit."""
import glob, struct, sys
import numpy as np

def groups(d):
    out = {}
    for f in sorted(glob.glob(f"{d}/t1e/chunk_*.bin")):
        b = open(f, "rb").read()
        rec = struct.unpack("<I", b[12:16])[0]
        cur = None
        for i in range(16, len(b) - rec + 1, rec):
            r = b[i:i + rec]
            n = struct.unpack("<f", r[4:8])[0]
            if r[0] == 0:
                key = r[1:4] + r[20:]
                cur = {} if key not in out else None
                if cur is not None:
                    out[key] = cur
            elif cur is not None:
                cur[r[1:4] + r[20:]] = n
    return out

def shares(g, drop_first):
    v = {k: max(n - 1.0, 0.0) if drop_first else n for k, n in g.items()}
    s = sum(v.values())
    return {k: x / s for k, x in v.items()} if s > 0 else None

MIN_VISITS = float(sys.argv[3]) if len(sys.argv) > 3 else 400.0
a, b = groups(sys.argv[1]), groups(sys.argv[2])
common = [k for k in a if k in b and len(a[k]) > 1 and len(b[k]) > 1 and sum(a[k].values()) >= MIN_VISITS]
print(f"root groups: run1 {len(a)}, run2 {len(b)}, matched (>= {MIN_VISITS:.0f} visits) {len(common)}")
for drop in (False, True):
    agree = mass = tv = cov = 0.0; t10 = []; n = 0
    for k in common:
        pa, pb = shares(a[k], drop), shares(b[k], drop)
        if pa is None or pb is None:
            continue
        n += 1
        ta, tb = max(pa, key=pa.get), max(pb, key=pb.get)
        agree += ta == tb
        mass += pb.get(ta, 0.0)
        tv += sum(min(pa.get(x, 0.0), pb.get(x, 0.0)) for x in set(pa) | set(pb))
        cov += len(set(a[k]) & set(b[k])) / len(set(a[k]) | set(b[k]))
        A = sorted(pa, key=pa.get, reverse=True)[:10]; B = sorted(pb, key=pb.get, reverse=True)[:10]
        t10.append(len(set(A) & set(B)) / 10)
    lab = "without first visit" if drop else "raw visit shares   "
    print(f"{lab}: n {n}; top turn same {agree / n:.3f}; run 2's share on run 1's top {mass / n:.3f}; "
          f"top-10 overlap {np.mean(t10):.3f}; shared mass (1 - TV) {tv / n:.3f}; children found by both {cov / n:.3f}")
