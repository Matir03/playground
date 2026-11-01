#!/usr/bin/env python3
"""Paired comparison of two steps-match game logs on the SAME seed (same openings per pair): per pair, A's score
(both colours) in each log; mean difference and its SE over pairs. Usage: paired.py base.jsonl other.jsonl ..."""
import json, math, sys


def scores(fn):
    d = {}
    for l in open(fn):
        g = json.loads(l)
        # winner is the seat (1 = first mover, 2 = second; else a draw); A moved first iff a_first
        w = g["winner"]
        s = 0.5 if w not in (1, 2) else float((w == 1) == g["a_first"])
        d.setdefault(g["pair"], []).append(s)
    return {p: sum(v) / len(v) for p, v in d.items() if len(v) == 2}


base = scores(sys.argv[1])
for fn in sys.argv[2:]:
    o = scores(fn)
    ks = sorted(set(base) & set(o))
    diff = [o[k] - base[k] for k in ks]
    n = len(diff)
    m = sum(diff) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in diff) / (n - 1))
    ub = math.sqrt(sum((o[k] - sum(o[j] for j in ks) / n) ** 2 for k in ks) / (n - 1) / n + sum(
        (base[k] - sum(base[j] for j in ks) / n) ** 2 for k in ks) / (n - 1) / n)
    print(f"{fn.split('/')[-1]}: {n} pairs, {sum(o[k] for k in ks)/n:.3f} vs base {sum(base[k] for k in ks)/n:.3f}: "
          f"diff {m:+.3f} +- {sd/math.sqrt(n):.3f} paired (unpaired SE {ub:.3f})")
