#!/usr/bin/env python3
"""Compare twin tier-2 searches (LATTICE_ROOTED_TWIN): the same queued node searched at several descents in flight.

Usage: twin_cmp.py <lattice-gen out dir> [base in flight]   (reads twin_w*.jsonl there)

Each line: id (node), inflight, q (the node's value target), n, expansions, kids [[cell, slot, weight, target], ...]
(target -1: no complete turn below that kid; weight: the per-variable prior weight the learner normalizes).
Against the base in flight (the most common, the cycle's 8), per other setting, over nodes searched by both:
  q: mean paired difference (+ SE) and mean |diff| of the node target (the best complete turn found: higher = the
     search found better turns), and their correlation;
  kids: mean kids with a target (coverage);
  top: per variable with >= 2 targeted kids in both, agreement of the best-target choice;
  KL: mean per-variable KL(base || other) of the normalized prior weights (epsilon-smoothed over the union of choices);
  exp: mean expansions per search.
Read the 16-vs-8 numbers against 4-vs-8: if they are no larger, 16 in flight changes the targets no more than a
smaller in-flight change does.
"""
import collections
import glob
import json
import math
import os
import sys


def load(d):
    by = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(d, "twin_w*.jsonl"))):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            j = json.loads(line)
            by[j["id"]][j["inflight"]] = j
    return by


def per_var(kids):
    v = collections.defaultdict(dict)
    for cell, slot, w, q in kids or []:
        v[cell][slot] = (w, q)
    return v


def kl(p, q, eps=1e-4):
    keys = set(p) | set(q)
    sp = sum(p.values()) or 1.0
    sq = sum(q.values()) or 1.0
    a = {k: p.get(k, 0.0) / sp + eps for k in keys}
    b = {k: q.get(k, 0.0) / sq + eps for k in keys}
    za, zb = sum(a.values()), sum(b.values())
    return sum((a[k] / za) * math.log((a[k] / za) / (b[k] / zb)) for k in keys)


def main():
    by = load(sys.argv[1])
    counts = collections.Counter(inf for d in by.values() for inf in d)
    if not counts:
        print("no twin lines")
        return
    # base: argv[2] if given, else the most common setting (ties: the median one, so 4/8/16 twins compare to 8)
    if len(sys.argv) > 2:
        base = int(sys.argv[2])
    else:
        top = max(counts.values())
        tied = sorted(k for k, v in counts.items() if v == top)
        base = tied[len(tied) // 2]
    print(f"twin_cmp: {len(by)} nodes; searches per in-flight setting {dict(sorted(counts.items()))}; base {base}")
    for other in sorted(k for k in counts if k != base):
        dq, kb, ko, top_n, top_ok, kls, eb, eo = [], [], [], 0, 0, [], [], []
        qb_all, qo_all = [], []
        for d in by.values():
            if base not in d or other not in d:
                continue
            b, o = d[base], d[other]
            eb.append(b["expansions"])
            eo.append(o["expansions"])
            if b["q"] is None or o["q"] is None:
                continue
            dq.append(o["q"] - b["q"])
            qb_all.append(b["q"])
            qo_all.append(o["q"])
            vb, vo = per_var(b["kids"]), per_var(o["kids"])
            kb.append(sum(1 for c in vb.values() for w, q in c.values() if q >= 0))
            ko.append(sum(1 for c in vo.values() for w, q in c.values() if q >= 0))
            for cell in set(vb) & set(vo):
                tb = {s: q for s, (w, q) in vb[cell].items() if q >= 0}
                to = {s: q for s, (w, q) in vo[cell].items() if q >= 0}
                if len(tb) >= 2 and len(to) >= 2:
                    top_n += 1
                    top_ok += max(tb, key=tb.get) == max(to, key=to.get)
                pb = {s: w for s, (w, q) in vb[cell].items()}
                po = {s: w for s, (w, q) in vo[cell].items()}
                if len(pb) >= 2 or len(po) >= 2:
                    kls.append(kl(pb, po))
        n = len(dq)
        if n < 2:
            print(f"  {other} vs {base}: too few paired nodes ({n})")
            continue
        m = sum(dq) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in dq) / (n - 1))
        ma, mb = sum(qb_all) / n, sum(qo_all) / n
        cov = sum((x - ma) * (y - mb) for x, y in zip(qb_all, qo_all))
        vx = sum((x - ma) ** 2 for x in qb_all)
        vy = sum((y - mb) ** 2 for y in qo_all)
        r = cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else float("nan")
        print(
            f"  {other:>3} vs {base}: {n} nodes; q diff {m:+.4f} +- {sd / math.sqrt(n):.4f} (mean |diff| {sum(abs(x) for x in dq) / n:.4f}, r {r:.3f}); "
            f"kids with targets {sum(ko) / n:.1f} vs {sum(kb) / n:.1f}; best-choice agreement {top_ok / max(top_n, 1):.3f} over {top_n} variables; "
            f"prior KL {sum(kls) / max(len(kls), 1):.4f} over {len(kls)} variables; expansions {sum(eo) / len(eo):.0f} vs {sum(eb) / len(eb):.0f}"
        )


if __name__ == "__main__":
    main()
