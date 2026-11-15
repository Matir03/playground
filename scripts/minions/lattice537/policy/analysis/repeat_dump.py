#!/usr/bin/env python3
"""Repeatability of root visit distributions with children matched by resulting position (LATGEN_ROOT_DUMP
files), 2026-11-14. Usage: repeat_dump.py <run1 dir> <run2 dir> [min visits]."""
import glob, sys, statistics as st

def load(d):
    out = {}
    for f in glob.glob(f"{d}/rootdump/w*.txt"):
        for line in open(f):
            p = line.split()
            if len(p) < 3 or p[0] in out:
                continue
            kids = {}
            for x in p[1:]:
                h, n = x.split(":")
                kids[h] = kids.get(h, 0) + int(n)
            out[p[0]] = kids
    return out

a, b = load(sys.argv[1]), load(sys.argv[2])
mv = float(sys.argv[3]) if len(sys.argv) > 3 else 400
common = [k for k in a if k in b and sum(a[k].values()) >= mv and sum(b[k].values()) >= mv]
ov = []; found = []; same = []; rank = []
for k in common:
    A, B = a[k], b[k]
    ov.append(len(set(A) & set(B)) / len(set(A) | set(B)))
    ta, tb = max(A, key=A.get), max(B, key=B.get)
    same.append(ta == tb)
    if ta in B:
        found.append(1); order = sorted(B, key=B.get, reverse=True); rank.append(order.index(ta) + 1)
    else:
        found.append(0)
print(f"roots matched {len(common)}; kids/root {st.median(len(a[k]) for k in common)}; children found by both {st.mean(ov):.3f}; "
      f"same top turn {st.mean(same):.3f}; run 1's top found by run 2 {st.mean(found):.3f}; when found: top {sum(r == 1 for r in rank) / len(rank):.3f}, "
      f"top 3 {sum(r <= 3 for r in rank) / len(rank):.3f}, top 10 {sum(r <= 10 for r in rank) / len(rank):.3f}")
