"""Kid-floor records (t2k/): coverage, and gen1365's kid values vs the equal-budget targets (within-cell)."""
import sys, numpy as np
from scipy.stats import spearmanr
d = sys.argv[1]
z = np.load(d + '.preds.npz')
nk = z['nkids'].astype(int); rec = np.repeat(np.arange(len(nk)), nk)
kq, kv, kn = z['kq'], z['kv'], z['kn']
sys.path.insert(0, '/home/matir/playground/python'); import minions_lattice_learner as L
_, k = L.load_t2([d], sub='t2k')
g = rec * 64 + k['cell']
ok = kq >= 0
print(f'{len(nk)} records, {len(kq)} kids ({len(kq)/len(nk):.1f}/rec); kids with a target {ok.mean():.3f}; '
      f'kid visits median {np.median(kn):.0f} (min {kn.min():.0f})')
print(f'targets mean {kq[ok].mean():.3f} sd {kq[ok].std():.3f}; net kid values mean {kv[ok].mean():.3f}; corr {np.corrcoef(kq[ok], kv[ok])[0,1]:.3f}')
gg = g[ok]; o = np.argsort(gg, kind='stable'); gs = gg[o]; a = kq[ok][o]; b = kv[ok][o]
br = np.flatnonzero(np.diff(gs)) + 1
rs, top, sizes = [], [], []
for x, y in zip(np.split(a, br), np.split(b, br)):
    sizes.append(len(x))
    if len(x) >= 2 and x.std() > 0 and y.std() > 0:
        rs.append(spearmanr(x, y)[0] if len(x) > 2 else np.sign((x[0]-x[1])*(y[0]-y[1])))
        top.append(x[np.argmax(y)] == x.max())
print(f'cells with >=2 targets: {sum(s >= 2 for s in sizes)} (kids/cell {np.mean(sizes):.1f}); within-cell Spearman net vs target {np.nanmean(rs):.3f}, top-1 {np.mean(top):.3f}')
