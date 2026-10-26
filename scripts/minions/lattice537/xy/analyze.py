"""x-vs-y disputed positions, judged by deep searches (2026-10-25, user's method).
  analyze.py DIR [NAME_A NAME_B] [PREFIX]
DIR holds disputed.json (select.py), posts.jsonl (lattice-pick of posts.bin: per position A's post then B's) and
roots.jsonl (the positions themselves). A pick's deep value = 1 - the post position's root value at 16k (for the side
that played it). Reported: which strategy's pick is better by the deep searches and by how much; how each 800-visit
search valued its own pick and the other's (None: never found); its root value vs the deep root value."""
import json, sys
import numpy as np

d = sys.argv[1]
na, nb = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("A", "B")
pre = sys.argv[4] if len(sys.argv) > 4 else ""
sel = json.load(open(f"{d}/{pre}disputed.json"))["selected"]


def rows(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if "checkpoints" in r:  # lattice-pick also writes per-position summary lines
            out[r["i"]] = r
    return out


import os
posts = rows(f"{d}/{pre}posts.jsonl")
roots = rows(f"{d}/{pre}roots.jsonl") if os.path.exists(f"{d}/{pre}roots.jsonl") else {}
ck = lambda r, j=-1: r["checkpoints"][j]
res = []
for i, s in enumerate(sel):
    pa, pb, rt = posts.get(2 * i), posts.get(2 * i + 1), roots.get(i)
    if not pa or not pb:
        continue
    rt = rt or {"checkpoints": [{"root_q": float("nan")}]}
    da, db = 1 - ck(pa)["root_q"], 1 - ck(pb)["root_q"]
    da4, db4 = 1 - ck(pa, min(1, len(pa["checkpoints"]) - 1))["root_q"], 1 - ck(pb, min(1, len(pb["checkpoints"]) - 1))["root_q"]
    res.append(dict(i=i, turn=s["turn"], da=da, db=db, da4=da4, db4=db4, deep_root=ck(rt)["root_q"],
                    av=s["a_value"], bv=s["b_value"], aa=s["a_on_a"], ab=s["a_on_b"], bb=s["b_on_b"], ba=s["b_on_a"]))
diff = np.array([r["da"] - r["db"] for r in res])
print(f"{len(res)} disputed positions. Deep value (last checkpoint) of {na}'s pick minus {nb}'s:")
print(f"   mean {diff.mean():+.3f} +- {diff.std(ddof=1) / np.sqrt(len(diff)):.3f}; {na} better by > 0.05 in {np.mean(diff > 0.05):.0%}, "
      f"{nb} better by > 0.05 in {np.mean(diff < -0.05):.0%}; the 4k checkpoint agrees in sign "
      f"{np.mean(np.sign([r['da4'] - r['db4'] for r in res]) == np.sign(diff)):.0%}")
print(f"   root value error vs the 16k root search: {na} {np.mean([abs(r['av'] - r['deep_root']) for r in res]):.3f}, "
      f"{nb} {np.mean([abs(r['bv'] - r['deep_root']) for r in res]):.3f} (bias {na} {np.mean([r['av'] - r['deep_root'] for r in res]):+.3f}, "
      f"{nb} {np.mean([r['bv'] - r['deep_root'] for r in res]):+.3f})")
f = lambda x: "  never found " if x is None else f"n {x[0]:4d} q {x[1]:.3f}"
print(f"\n turn  deep: {na:>6s} {nb:>6s}  root: {na:>5s} {nb:>5s} deep | {na} on own / other's pick | {nb} on own / other's pick")
for r in sorted(res, key=lambda r: r["da"] - r["db"]):
    print(f" {r['turn']:4d}  {r['da']:11.3f} {r['db']:6.3f}  {r['av']:11.3f} {r['bv']:5.3f} {r['deep_root']:.3f} | "
          f"{f(r['aa'])} / {f(r['ab'])} | {f(r['bb'])} / {f(r['ba'])}")
# Which search valued the deep-better pick correctly? Each search's own preference vs the deep verdict.
ok = [r for r in res if r["ab"] and r["ba"]]
if ok:
    a_pref = np.array([r["aa"][1] - r["ab"][1] for r in ok])
    b_pref = np.array([r["bb"][1] - r["ba"][1] for r in ok])
    dd = np.array([r["da"] - r["db"] for r in ok])
    print(f"\nboth picks in both trees: {len(ok)}; corr of the deep gap with {na}'s own gap {np.corrcoef(a_pref, dd)[0, 1]:+.2f}, "
          f"with {nb}'s {np.corrcoef(-b_pref, dd)[0, 1]:+.2f}")
    print(f"   other's pick, visits: {na} gave {nb}'s pick median {np.median([r['ab'][0] for r in ok]):.0f}, "
          f"{nb} gave {na}'s median {np.median([r['ba'][0] for r in ok]):.0f}")
