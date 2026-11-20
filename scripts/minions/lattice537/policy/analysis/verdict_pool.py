#!/usr/bin/env python3
"""Deep verdicts on search arms' choices (2026-11-19): from each arm's first_turns.jsonl (one 32k search per pool
position, LATGEN_FIRST_TURN_ONLY), the positions every arm searched; the distinct posts of the arms' own choices
(most visited turn, "best") where they differ go to posts.bin for a common deep judge (lattice-pick).
  verdict_pool.py OUT ARM_DIR... -> OUT/posts.bin, OUT/index.json"""
import json, struct, sys
out, dirs = sys.argv[1], sys.argv[2:]
arms = {}
for d in dirs:
    m = {}
    bad = 0
    for l in open(f"{d}/first_turns.jsonl"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            bad += 1
            continue
        if r.get("best"):
            m.setdefault(r["pos"], r)
    if bad:
        print(f"warning: skipped {bad} malformed lines in {d}/first_turns.jsonl", file=sys.stderr)
    arms[d.rstrip("/").split("/")[-2]] = m
common = set.intersection(*(set(m) for m in arms.values()))
posts, idx, rows = [], {}, []
for p in sorted(common):
    picks = {a: m[p]["best"]["post"] for a, m in arms.items()}
    if len(set(picks.values())) < 2:
        rows.append({"pos": p, "picks": picks, "same": True})
        continue
    for x in picks.values():
        if x not in idx:
            idx[x] = len(posts)
            posts.append(x)
    rows.append({"pos": p, "picks": picks, "same": False,
                 "search": {a: [m[p]["best"]["ne"], m[p]["best"]["v"], m[p]["root_v"]] for a, m in arms.items()}})
recs = [bytes.fromhex(x) for x in posts]
assert len(set(map(len, recs))) == 1
with open(f"{out}/posts.bin", "wb") as f:
    f.write(b"MOPN" + struct.pack("<I", len(recs[0])) + b"".join(recs))
json.dump({"arms": list(arms), "post_index": idx, "rows": rows}, open(f"{out}/index.json", "w"))
print(f"{len(common)} positions searched by all {len(arms)} arms; all agree at {sum(r['same'] for r in rows)}; "
      f"{len(posts)} distinct posts to judge")
