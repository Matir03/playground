"""Harvested target vs gen1365 prediction, by source (kid pad tag: 1 root lattice, 2 subtree inner, 3 subtree root)."""
import sys, glob, numpy as np
sys.path.insert(0, '/home/matir/playground/python')
import minions_lattice_learner as L
d = sys.argv[1]
z = np.load(d + '.preds.npz')
_, kids = L.load_t2([d], sub='t2h')
nk = z['nkids'].astype(int)
off = np.cumsum(nk) - nk
src = kids['pad'][off] & 0xff
nv, q, n = z['nv'], z['q'], z['n']
rec = np.repeat(np.arange(len(nk)), nk)
kv, kq = z['kv'], z['kq']
print(f'{len(nk)} records')
for s in (1, 2, 3):
    m = src == s
    if not m.any():
        continue
    e = q[m] - nv[m]
    km = (src[rec] == s) & (kq >= 0)
    ke = kq[km] - kv[km]
    c = np.corrcoef(q[m], nv[m])[0, 1]
    print(f'src {s}: {m.sum():7d} records ({m.mean():.2f}); node target {q[m].mean():.3f} vs net {nv[m].mean():.3f}: '
          f'bias {e.mean():+.3f} sd {e.std():.3f} corr {c:.2f}; kids w/ target {km.sum()}: bias {ke.mean():+.3f} sd {ke.std():.3f}')
    for lo, hi in ((200, 400), (400, 1000), (1000, 1e9)):
        mm = m & (n >= lo) & (n < hi)
        if mm.sum() > 50:
            print(f'      visits {lo}-{hi:.0f}: {mm.sum():6d}  bias {(q[mm]-nv[mm]).mean():+.3f}  corr {np.corrcoef(q[mm], nv[mm])[0,1]:.2f}')
