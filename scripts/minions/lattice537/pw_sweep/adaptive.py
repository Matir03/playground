#!/usr/bin/env python3
"""Adaptive widening sweep (user, 2026-10-11): k = ceil(c * n^alpha) at every
tier-1 node. At each root budget N:
  1. level: from c=4 (alpha 0.5), step c x2 or /2 while the step wins
     head-to-head (> 0.5 over 64 games);
  2. shape: at the best level, step alpha by 0.15 up or down while it wins,
     with c rescaled so the root's turns at the budget stay the same
     (c' = c * N^(0.5 - alpha')): only how early nodes widen changes.
Gen 660 both seats, the champion's even openings, 32 pairs. Results append
to results.txt and adaptive.json (cached: a rerun skips finished matches)."""
import json, os, re, subprocess, time

O = "/home/matir/playground/data/models/minions/lattice537/pw_sweep"
NET = "data/models/minions/lattice537/nets/gen660"
CACHE = f"{O}/adaptive.json"
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def spec(c, a):
    return f"pw={c:.4g}/{a:.3g}:vprior=100:{NET}"


def score(n, a, b):
    key = f"{n} {spec(*a)} {spec(*b)}"
    if key in cache:
        return cache[key]
    log = f"{O}/ad_n{n}_{a[0]:.3g}_{a[1]:.3g}_vs_{b[0]:.3g}_{b[1]:.3g}.log"
    t = time.time()
    with open(log, "w") as f:
        subprocess.run(
            f"source scripts/ort-env.sh >/dev/null; {O}/minions-engine steps-match --a '{spec(*a)}' --b '{spec(*b)}' "
            f"--pairs 32 --n1 {n} --threads 16 --seed {n * 7 + len(cache)} --openings {O}/openings.bin",
            shell=True, executable="/bin/bash", cwd="/home/matir/playground", stdout=f, stderr=subprocess.STDOUT,
        )
    m = re.search(r"^A score ([0-9.]+) \+- ([0-9.]+)", open(log).read(), re.M)
    s = float(m.group(1)) if m else None
    cache[key] = s
    json.dump(cache, open(CACHE, "w"), indent=1)
    with open(f"{O}/results.txt", "a") as r:
        r.write(f"{time.strftime('%H:%M')} adaptive n {n}: (c {a[0]:.3g}, a {a[1]:.3g}) vs (c {b[0]:.3g}, a {b[1]:.3g}): "
                f"{s} ({(time.time() - t) / 60:.0f} min)\n")
    return s


def climb(n, best, step):
    """Step `best` with `step` (up, then down) while the stepped one wins."""
    for d in (+1, -1):
        moved = False
        while True:
            cand = step(best, d)
            if cand is None:
                break
            s = score(n, cand, best)
            if s is None or s <= 0.5:
                break
            best, moved = cand, True
        if moved:
            break
    return best


def level_step(p, d):
    c = p[0] * (2 if d > 0 else 0.5)
    return (c, p[1]) if 0.5 <= c <= 64 else None


def shape_step(n):
    def f(p, d):
        a = round(p[1] + 0.15 * d, 3)
        if not 0.2 <= a <= 0.95:
            return None
        return (p[0] * n ** (p[1] - a), a)
    return f


out = {}
for n in [800, 200, 1600]:
    lvl = climb(n, (4.0, 0.5), level_step)
    best = climb(n, lvl, shape_step(n))
    out[n] = best
    with open(f"{O}/results.txt", "a") as r:
        r.write(f"{time.strftime('%H:%M')} adaptive n {n}: BEST c {best[0]:.3g}, alpha {best[1]:.3g} "
                f"(root turns at budget {best[0] * n ** best[1]:.0f})\n")
with open(f"{O}/results.txt", "a") as r:
    r.write(f"{time.strftime('%H:%M')} adaptive done: {out}\n")
