"""refute.sh output: each rule's value of the opponent's position after each disputed pick, at 100..800 visits, vs the
16k plain-max value. Positive error = the opponent's position looks better for the opponent than at 16k (pick looks
worse); negative = the opponent's best reply is not yet seen (refutation hidden).
  refute.py DIR NAME_A NAME_B"""
import json, sys
import numpy as np
d, na, nb = sys.argv[1:4]
rows = lambda p: {json.loads(l)["i"]: json.loads(l) for l in open(p)}
deep, ra, rb = rows(f"{d}/r3_posts.jsonl"), rows(f"{d}/rf_a.jsonl"), rows(f"{d}/rf_b.jsonl")
for who, par in (("A's picks (posts 0, 2, ..)", 0), ("B's picks (posts 1, 3, ..)", 1)):
    print(f"after {who.replace('A', na).replace('B', nb)}: opponent value error vs 16k (mean, mean |err|) by visits")
    for name, r in ((na, ra), (nb, rb)):
        out = []
        for j in range(4):
            e = [r[i]["checkpoints"][j]["root_q"] - deep[i]["checkpoints"][-1]["root_q"] for i in deep if i % 2 == par and i in r]
            out.append(f"{r[next(iter(r))]['checkpoints'][j]['visits']:4d}: {np.mean(e):+.3f} {np.mean(np.abs(e)):.3f}")
        print(f"   {name:6s} " + "   ".join(out))
