#!/usr/bin/env python3
"""Root-value calibration of one side of steps-match game logs (2026-11-03, the user's bsn question: how calibrated is
each search's root value, and how does that change with visits?).

usage: calib.py SIDE LABEL log.jsonl [...]   (SIDE a or b: whose searches)
Per search: the root value (for the mover) vs the mover's game result (1 win, 0 loss, 0.5 draw). Prints searches,
Brier, mean bias (value - result), calibration slope/intercept of result on logit(value) (logistic fit), and the same
for turns >= 6 (midgame on)."""
import json, math, sys

def fit(xs, ys, iters=50):
    # logistic regression y ~ sigmoid(a + b x) by Newton
    a, b = 0.0, 1.0
    for _ in range(iters):
        ga = gb = haa = hab = hbb = 0.0
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-(a + b * x)))
            w = p * (1 - p)
            ga += y - p; gb += (y - p) * x
            haa += w; hab += w * x; hbb += w * x * x
        det = haa * hbb - hab * hab
        if det <= 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a += da; b += db
        if abs(da) + abs(db) < 1e-9:
            break
    return a, b

side, label, files = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = []
for f in files:
    for l in open(f):
        g = json.loads(l)
        w = g.get('winner')
        for t in g['turns']:
            if t.get('mover') != side:
                continue
            s = t.get('search') or {}
            v = s.get('value')
            if v is None:
                continue
            # winner: 1 first seat, 2 second, 3 draw (game.rs); a turn's 'side' is the mover's seat (0/1)
            r = 0.5 if w in (None, 0, 3) else (1.0 if w == t['side'] + 1 else 0.0)
            rows.append((t.get('turn', 0), min(max(v, 1e-4), 1 - 1e-4), r))

def report(rs, tag):
    if not rs:
        return f"{tag}: none"
    br = sum((v - r) ** 2 for _, v, r in rs) / len(rs)
    bias = sum(v - r for _, v, r in rs) / len(rs)
    xs = [math.log(v / (1 - v)) for _, v, _ in rs]
    a, b = fit(xs, [r for *_, r in rs])
    return f"{tag}: n {len(rs)}, Brier {br:.4f}, bias {bias:+.4f}, slope {b:.3f}, intercept {a:+.3f}"

print(f"{label}: {report(rows, 'all')} | {report([x for x in rows if x[0] >= 6], 'turn>=6')}")
