"""Per side: mean root children, top-candidate visit share, chosen-candidate visits, over a match log (first K turns)."""
import json, sys
import numpy as np
K = int(sys.argv[1])
for f in sys.argv[2:]:
    st = {}
    for l in open(f):
        g = json.loads(l)
        for t in g["turns"][:K]:
            se = t.get("search") or {}
            if not se.get("cands"):
                continue
            c = se["cands"]
            v = [x.get("n", x.get("visits", 0)) if isinstance(x, dict) else x[1] for x in c]
            s = st.setdefault(t["mover"], [[], [], []])
            s[0].append(se["kids"]); s[1].append(max(v) / max(se["visits"], 1)); s[2].append(se["value"])
    print(f, {k: (round(np.mean(a), 1), round(np.mean(b), 3), round(np.mean(c), 3), len(a)) for k, (a, b, c) in st.items()})
