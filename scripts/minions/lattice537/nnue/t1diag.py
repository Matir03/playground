"""Per side, over a match log's first K turns: mean tier-1 search diagnostics (the 'search.t1' block, 2026-11-05).
Usage: t1diag.py K log.jsonl"""
import json, sys
import numpy as np
K = int(sys.argv[1])
keys = ["nodes", "max_depth", "widenings", "dropped", "abandoned", "waits", "expand_rows", "value_rows", "eval_calls", "eval_secs", "advance_secs", "prep_secs", "feed_secs", "adv_calls", "passes", "lat_secs", "root_expand_rows"]
st = {}
for l in open(sys.argv[2]):
    g = json.loads(l)
    side_a = "a" if g["a_first"] else "b"
    for t in g["turns"][:K]:
        se = t.get("search") or {}
        if "t1" not in se:
            continue
        s = st.setdefault(t["mover"], {k: [] for k in keys + ["kids", "secs"]})
        for k in keys:
            s[k].append(se["t1"].get(k, 0))
        s["kids"].append(se["kids"]); s["secs"].append(se["secs"])
for side, s in sorted(st.items()):
    print(side, " ".join(f"{k} {np.mean(v):.1f}" for k, v in s.items()), f"n {len(s['kids'])}")
