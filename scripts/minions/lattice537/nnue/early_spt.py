"""Seconds per searched turn over each game's first K turns (same openings across arms -> same game phase)."""
import json, sys
K = int(sys.argv[1])
for f in sys.argv[2:]:
    s = []
    for l in open(f):
        g = json.loads(l)
        for t in g["turns"][:K]:
            se = t.get("search") or {}
            if se.get("visits"):
                s.append(se["secs"])
    print(f, f"first {K} turns: {sum(s)/max(len(s),1):.3f} s/turn over {len(s)}")
