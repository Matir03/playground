"""Horizon optimism: each root turn's static value when found (its first log value: the net's value of the position
after it, for the root mover) vs its searched value at the end (max backup), by final visits. Deep trees."""
import glob, os, sys, numpy as np
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m
T = os.environ.get('TREES', '/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees')
rows = []
for p in sorted(glob.glob(T + '/pos_*.bin.zst')):
    if '.lat.' in p:
        continue
    t = m.load(p)
    N = int(t.n_nodes)
    first = np.array([t.log(j)[1][0] if len(t.log(j)[1]) else np.nan for j in range(N)])
    vm = first.copy()
    for j in range(N - 1, -1, -1):
        ks = t.kids[j]
        if ks and np.isnan(t.terminal[j]):
            vm[j] = (1 - vm[ks]).max()
        elif not np.isnan(t.terminal[j]):
            vm[j] = t.terminal[j]
    for c in t.kids[0]:
        if np.isnan(t.terminal[c]):
            rows.append((t.n[c], 1 - first[c], 1 - vm[c]))
r = np.array(rows)
print(f'{len(r)} root turns')
for lo, hi in ((1, 4), (4, 16), (16, 64), (64, 256), (256, 1024), (1024, 4096), (4096, 1e9)):
    mm = (r[:, 0] >= lo) & (r[:, 0] < hi)
    if mm.sum() > 10:
        d = r[mm, 2] - r[mm, 1]
        print(f'  visits {lo:5d}-{hi:<7.0f}: {mm.sum():6d} turns  static {r[mm,1].mean():.3f}  searched {r[mm,2].mean():.3f}  searched-static {d.mean():+.3f} (sd {d.std():.3f})')
