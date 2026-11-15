#!/usr/bin/env python3
"""32k-visit deep trees vs fresh 800-visit searches of the same positions (2026-11-14).

Usage: deepcmp.py <deepcmp dir> <run prefix, e.g. prod> [runs...]. Deep: run32k trees (minions_t1tree) joined with
deep_roots.txt (positions of root turns); its visit shares and completed-Q (Gumbel, uniform prior) shares over root
turns. 800s: LATGEN_ROOT_DUMP files. Exact matches by position hash; "family" = within 2 board cells."""
import glob, sys, statistics as st, numpy as np
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m
N = 49
import os
D = os.environ.get('DEEP_TREES', '/home/matir/playground/data/models/minions/lattice537/deep/run32k/trees')
ROOTS = os.environ.get('DEEP_ROOTS', 'deep_roots.txt')
d = sys.argv[1]; prefix = sys.argv[2]
runs = sorted(glob.glob(f'{d}/{prefix}_[0-9]'))

def dist(a, b):
    return sum(a[i] != b[i] or a[N + i] != b[N + i] for i in range(N))

deep = {}
for line in open(f'{d}/{ROOTS}'):
    p = line.split()
    if len(p) < 3:
        continue
    kids = {}
    for x in p[2:]:
        node, h, hx = x.split(':')
        kids[int(node)] = (h, bytes.fromhex(hx))
    deep[p[1]] = (int(p[0]), kids)

def load_run(r):
    out = {}
    for f in glob.glob(f'{r}/rootdump/w*.txt'):
        for line in open(f):
            p = line.split()
            if len(p) < 3 or p[0] in out:
                continue
            kids = {}
            for x in p[1:]:
                q = x.split(':')
                kids[q[0]] = (kids.get(q[0], (0, None))[0] + int(q[1]), bytes.fromhex(q[2]) if len(q) > 2 else None)
            out[p[0]] = kids
    return out

R = [load_run(r) for r in runs]
print(f"deep trees with rebuilt root turns: {len(deep)}; runs: {[r.split('/')[-1] for r in runs]}, roots per run {[len(x) for x in R]}")
S = {k: [] for k in ("deep_top_vis", "deep_top3_vis", "deep_eff_vis", "deep_top_cq", "deep_eff_cq", "cq_top_is_vis_top",
                     "found", "exact_top", "fam_top", "share_on_deep_top", "share_on_deep_topfam", "share_on_deep_top10",
                     "s800_top", "s800_eff", "rank_deep_top", "cq_found", "cq_fam_top")}
for rh, (i, dk) in deep.items():
    t = m.load(f'{D}/pos_{i:04d}.bin.zst')
    nodes = [c for c in dk if c < t.n_nodes]
    if len(nodes) < 2:
        continue
    n = np.array([float(t.n[c]) for c in nodes]); q = np.array([1.0 - float(t.q[c]) for c in nodes])
    pv = n / n.sum()
    qn = (q - q.min()) / max(q.max() - q.min(), 1e-6)
    s = (50 + n.max()) * 0.1 * qn; pc = np.exp(s - s.max()); pc /= pc.sum()
    top = int(np.argmax(n)); ctop = int(np.argmax(pc))
    S["deep_top_vis"].append(pv[top]); S["deep_top3_vis"].append(np.sort(pv)[-3:].sum())
    S["deep_eff_vis"].append(1 / (pv ** 2).sum()); S["deep_top_cq"].append(pc[ctop]); S["deep_eff_cq"].append(1 / (pc ** 2).sum())
    S["cq_top_is_vis_top"].append(top == ctop)
    th, thx = dk[nodes[top]]; ch, chx = dk[nodes[ctop]]
    top10 = {dk[nodes[j]][0] for j in np.argsort(-n)[:10]}
    dhex = {x[0]: x[1] for x in dk.values()}
    for run in R:
        if rh not in run:
            continue
        kids = run[rh]; tot = sum(v[0] for v in kids.values())
        if tot < 400:
            continue
        sh = {h: v[0] / tot for h, v in kids.items()}
        r_top = max(sh, key=sh.get)
        hexes = {h: dhex.get(h, v[1]) for h, v in kids.items()}
        S["found"].append(th in kids); S["cq_found"].append(ch in kids)
        S["exact_top"].append(r_top == th)
        rt_hex = hexes.get(r_top)
        S["fam_top"].append(rt_hex is not None and dist(rt_hex, thx) <= 2)
        S["cq_fam_top"].append(rt_hex is not None and dist(rt_hex, chx) <= 2)
        S["share_on_deep_top"].append(sh.get(th, 0.0))
        S["share_on_deep_topfam"].append(sum(sh[h] for h in kids if hexes.get(h) is not None and dist(hexes[h], thx) <= 2))
        S["share_on_deep_top10"].append(sum(sh.get(h, 0.0) for h in top10))
        p = np.array(list(sh.values())); S["s800_top"].append(p.max()); S["s800_eff"].append(1 / (p ** 2).sum())
        if th in kids:
            S["rank_deep_top"].append(sorted(sh, key=sh.get, reverse=True).index(th) + 1)
f = lambda k: f"{np.mean(S[k]):.3f}" if S[k] else "-"
md = lambda k: f"{np.median(S[k]):.1f}" if S[k] else "-"
print(f"deep (32k): top visit share {f('deep_top_vis')}, top-3 {f('deep_top3_vis')}, effective turns by visits {md('deep_eff_vis')}; "
      f"cq: top share {f('deep_top_cq')}, effective turns {md('deep_eff_cq')}; cq top = visit top {f('cq_top_is_vis_top')}")
print(f"800s ({prefix}, {len(S['found'])} searches): top share {f('s800_top')}, effective turns {md('s800_eff')}")
print(f"  deep's top turn: found {f('found')}; is the 800's top {f('exact_top')}; 800's top within 2 cells of it {f('fam_top')}; "
      f"its share in the 800 {f('share_on_deep_top')} (family {f('share_on_deep_topfam')}); 800 mass on deep's top 10 {f('share_on_deep_top10')}; "
      f"rank when found median {md('rank_deep_top')}")
print(f"  deep's cq-top turn: found {f('cq_found')}; 800's top within 2 cells of it {f('cq_fam_top')}")
