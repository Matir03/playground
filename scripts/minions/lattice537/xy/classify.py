"""Where does strategy A beat B and vice versa (2026-10-26, user)? From an x-vs-y dir (select.py r2_ pools searched
by lattice-pick to 4k): per disputed position the deep value of each pick (1 - root_q of its post position, last
checkpoint), and
  how the loser failed on the winner's pick: never found / neglected (<= 4 visits) / thin (5-15) / discounted
  (>= 16 visits but rated below its own pick); for discounted, the loser's value of the winner's pick vs its deep value
  where: by turn, by how decided the root was, by root breadth, and by what the picks differ in (moves, spawns, other)
Usage: classify.py DIR NAME_A NAME_B [PREFIX (r2_)] [MARGIN (0.05)]"""
import json, sys, collections
import numpy as np

d, na, nb = sys.argv[1], sys.argv[2], sys.argv[3]
pre = sys.argv[4] if len(sys.argv) > 4 else "r2_"
M = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
sel = json.load(open(f"{d}/{pre}disputed.json"))["selected"]
rows = {r["i"]: r for r in map(json.loads, open(f"{d}/{pre}posts.jsonl")) if "checkpoints" in r}


def toks(label):
    return set(t for g in label.split("  ") for t in g.split(" ") if t)


def kind(t):
    return "move" if "→" in t else ("spawn" if ("@" in t or t.startswith("+")) else "other")


P = []
for i, s in enumerate(sel):
    if 2 * i not in rows or 2 * i + 1 not in rows:
        continue
    da = 1 - rows[2 * i]["checkpoints"][-1]["root_q"]
    db = 1 - rows[2 * i + 1]["checkpoints"][-1]["root_q"]
    diff = toks(s["a_pick"]) ^ toks(s["b_pick"])
    kinds = sorted(set(kind(t) for t in diff)) or ["none"]
    P.append(dict(s=s, da=da, db=db, gap=da - db, kinds="+".join(kinds), turn=s["turn"],
                  root=(s["a_value"] + s["b_value"]) / 2, breadth=(s["a_kids"] + s["b_kids"]) / 2))
gap = np.array([p["gap"] for p in P])
print(f"{len(P)} disputed positions; deep value of {na}'s pick minus {nb}'s: mean {gap.mean():+.4f} +- {gap.std(ddof=1) / np.sqrt(len(gap)):.4f}; "
      f"{na} better by > {M}: {np.mean(gap > M):.1%}, {nb} better by > {M}: {np.mean(gap < -M):.1%}, within: {np.mean(abs(gap) <= M):.1%}")


def failure(loser_on_winner, loser_on_own, deep_winner):
    if not loser_on_winner:
        return "never found", None
    n, q = loser_on_winner
    if n <= 4:
        return "neglected (<= 4 visits)", None
    if n < 16:
        return "thin (5-15 visits)", None
    if loser_on_own and q < loser_on_own[1]:
        return "discounted (>= 16 visits, rated lower)", q - deep_winner
    return "searched, rated higher, not played", None


print(f"\nHow the loser failed on the winner's pick (positions where the gap exceeds {M}):")
for win, lose, key_lw, key_ll, sign in ((na, nb, "b_on_a", "b_on_b", 1), (nb, na, "a_on_b", "a_on_a", -1)):
    c, under = collections.Counter(), []
    for p in P:
        if sign * p["gap"] <= M:
            continue
        deep_w = p["da"] if sign > 0 else p["db"]
        f, u = failure(p["s"][key_lw], p["s"][key_ll], deep_w)
        c[f] += 1
        if u is not None:
            under.append(u)
    tot = sum(c.values())
    print(f"  {win} right, {lose} wrong ({tot}): " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    if under:
        print(f"      discounted: {lose}'s value of {win}'s pick minus its deep value: mean {np.mean(under):+.3f} (median {np.median(under):+.3f}, n {len(under)})")


def table(name, key, edges, fmt):
    print(f"\nBy {name}:  bucket  n  mean gap ({na} - {nb})  {na} better  {nb} better")
    for lo, hi in edges:
        g = np.array([p["gap"] for p in P if lo <= p[key] < hi])
        if len(g):
            print(f"  {fmt(lo, hi):>14s} {len(g):4d}  {g.mean():+.4f} +- {g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0:.4f}  "
                  f"{np.mean(g > M):6.1%}  {np.mean(g < -M):6.1%}")


table("turn", "turn", [(0, 5), (5, 9), (9, 13), (13, 99)], lambda a, b: f"turn {a}-{b - 1}" if b < 99 else f"turn {a}+")
table("root value (mover)", "root", [(0, 0.3), (0.3, 0.45), (0.45, 0.55), (0.55, 0.7), (0.7, 1.01)], lambda a, b: f"{a:.2f}-{min(b, 1):.2f}")
table("root children", "breadth", [(0, 150), (150, 300), (300, 500), (500, 1e9)], lambda a, b: f"{a:.0f}-{b:.0f}" if b < 1e9 else f"{a:.0f}+")
print(f"\nBy what the picks differ in:  kinds  n  mean gap  {na} better  {nb} better")
for k in sorted(set(p["kinds"] for p in P)):
    g = np.array([p["gap"] for p in P if p["kinds"] == k])
    print(f"  {k:>18s} {len(g):4d}  {g.mean():+.4f}  {np.mean(g > M):6.1%}  {np.mean(g < -M):6.1%}")
