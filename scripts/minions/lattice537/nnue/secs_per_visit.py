"""Mean search seconds per visit (and per turn) of each side in a steps-match game log. Usage: secs_per_visit.py log.jsonl"""
import json, sys
import numpy as np
s = {"a": [[], []], "b": [[], []]}
for l in open(sys.argv[1]):
    g = json.loads(l)
    for t in g["turns"]:
        se = t.get("search") or {}
        if se.get("secs") and se.get("visits"):
            s[t["mover"]][0].append(se["secs"])
            s[t["mover"]][1].append(se["visits"])
for k, (a, v) in s.items():
    print(f"{k} {sum(a) / max(sum(v), 1):.6f} {np.mean(a):.3f} {len(a)}")
