"""Value quality of nets on the deep trees' root turns (deep-states --net outputs rs_<net>.bin):
per root, rank the found turns by the net's value (root mover: 1 - v of the turn's position) and
compare with the 32k search: within-root Spearman vs negamax / 32k mean, top-1 hit on the negamax
best, and the regret (negamax best minus negamax of the net's argmax). Usage: vq.py rs_a.bin rs_b.bin ..."""
import sys, struct, numpy as np
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m
from scipy.stats import spearmanr

TREES = '/home/matir/playground/data/models/minions/lattice537/deep/run32k/trees'
cache = {}

def truth(i):
    if i not in cache:
        t = m.load(f'{TREES}/pos_{i:04d}.bin.zst')
        N = int(t.n_nodes)
        first = np.array([t.log(j)[1][0] for j in range(N)], dtype=np.float64)
        vm = first.copy()
        for j in range(N - 1, -1, -1):
            ks = t.kids[j]
            if ks and np.isnan(t.terminal[j]):
                vm[j] = (1 - vm[ks]).max()
        r = np.array(t.kids[0])
        cache[i] = (r, 1 - vm[r], 1 - t.q[r], t.n[r])
    return cache[i]

def read(path):
    out = {}
    with open(path, 'rb') as f:
        while True:
            hb = f.read(12)
            if len(hb) < 12:
                break
            i, rows, tl = struct.unpack('<3I', hb)
            rec = np.frombuffer(f.read(rows * (8 + 2 * tl)), dtype=np.uint8).reshape(rows, 8 + 2 * tl)
            node = rec[:, :4].copy().view('<u4')[:, 0]
            v = rec[:, 4:8].copy().view('<f4')[:, 0]
            out[i] = dict(zip(node.tolist(), v.tolist()))
    return out

nets = {p: read(p) for p in sys.argv[1:]}
common = set.intersection(*(set(d) for d in nets.values()))
for p, d in nets.items():
    sn, sm, hit, reg, mv = [], [], [], [], []
    for i in sorted(common):
        r, neg, mean32, n = truth(i)
        if len(r) < 5:
            continue
        nv = np.array([1 - d[i].get(int(c), np.nan) for c in r])
        ok = ~np.isnan(nv)
        if ok.sum() < 5:
            continue
        sn.append(spearmanr(nv[ok], neg[ok])[0]); sm.append(spearmanr(nv[ok], mean32[ok])[0])
        a = np.flatnonzero(ok)[np.argmax(nv[ok])]
        hit.append(a == np.argmax(np.where(ok, neg, -9))); reg.append(neg[ok].max() - neg[a])
        mv.append(nv[ok].mean())
    print(f'{p.split("/")[-1]:28s} roots {len(sn)}  spearman vs negamax {np.nanmean(sn):.3f}  vs 32k mean {np.nanmean(sm):.3f}  '
          f'top1 {np.mean(hit):.3f}  regret {np.mean(reg):.4f}  mean value {np.mean(mv):.3f}')
