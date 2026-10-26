"""x-vs-y disputed positions (2026-10-25, user): from a `steps-match --shadow` log (both players search every position),
pick the positions where the two strategies' chosen turns differ, ranked by their root-value gap, and write the
pools for deep re-search: roots.bin (the positions) and posts.bin (for each, the position after A's pick then after
B's pick), plus disputed.json (both searches' views of both picks).
  select.py LOG OUTDIR [TOP] [PREFIX] [gap | random:SEED]
random:SEED draws TOP distinct disputed positions at random instead of the largest root-value gaps; files get PREFIX."""
import json, struct, sys

log, out = sys.argv[1], sys.argv[2]
top = int(sys.argv[3]) if len(sys.argv) > 3 else 30
pre = sys.argv[4] if len(sys.argv) > 4 else ""
mode = sys.argv[5] if len(sys.argv) > 5 else "gap"
rows = []
for line in open(log):
    g = json.loads(line)
    for t in g["turns"]:
        s, h = t.get("search"), t.get("shadow")
        if not s or not h:
            continue
        a, b = (s, h) if t["mover"] == "a" else (h, s)
        if a["played"] == b["played"]:
            continue
        ca = {c["label"]: c for c in a["cands"]}
        cb = {c["label"]: c for c in b["cands"]}
        pa, pb = ca[a["played"]], cb[b["played"]]
        if not pa.get("post") or not pb.get("post"):
            continue
        rows.append({
            "pos": t["pos"], "turn": t["turn"], "mover": t["mover"],
            "a_value": a["value"], "b_value": b["value"],
            "a_pick": a["played"], "b_pick": b["played"],
            "a_post": pa["post"], "b_post": pb["post"],
            # each search's view of its own pick and of the other's (None: never found)
            "a_on_a": [pa["n"], pa["q"]], "b_on_b": [pb["n"], pb["q"]],
            "a_on_b": [ca[b["played"]]["n"], ca[b["played"]]["q"]] if b["played"] in ca else None,
            "b_on_a": [cb[a["played"]]["n"], cb[a["played"]]["q"]] if a["played"] in cb else None,
            "a_kids": a["kids"], "b_kids": b["kids"],
        })
n_all = sum(1 for line in open(log) for t in json.loads(line)["turns"] if t.get("search") and t.get("shadow"))
rows.sort(key=lambda r: -abs(r["a_value"] - r["b_value"]))
if mode.startswith("random:"):
    import random
    # distinct positions only (seat-swapped pairs repeat their openings)
    seen, uniq = set(), []
    for r in rows:
        if r["pos"] not in seen:
            seen.add(r["pos"])
            uniq.append(r)
    random.Random(int(mode.split(":")[1])).shuffle(uniq)
    rows_sel = uniq[:top]
else:
    rows_sel = rows[:top]
sel = rows_sel
def pool(path, hexes):
    recs = [bytes.fromhex(x) for x in hexes]
    assert len(set(map(len, recs))) == 1
    with open(path, "wb") as f:
        f.write(b"MOPN" + struct.pack("<I", len(recs[0])) + b"".join(recs))
pool(f"{out}/{pre}roots.bin", [r["pos"] for r in sel])
pool(f"{out}/{pre}posts.bin", [x for r in sel for x in (r["a_post"], r["b_post"])])
json.dump({"positions": n_all, "differing": len(rows), "selected": sel}, open(f"{out}/{pre}disputed.json", "w"))
print(f"{n_all} positions searched by both, picks differ at {len(rows)}; selected {len(sel)} "
      f"(value gap {abs(sel[-1]['a_value'] - sel[-1]['b_value']):.3f} .. {abs(sel[0]['a_value'] - sel[0]['b_value']):.3f})")
