"""Side-to-move gap: a position's own value vs the values after the turns searched from it.

At every non-terminal node with >= 2 children: V0 = its first value (net, side to move),
best = max over children of (1 - child's first value), mean = mean of the same. A positive
V0 - best means the net expects more for the side to move than any turn tier 2 found
reaches (as valued by the net after the turn)."""
import glob, sys, numpy as np
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m

out = {0: [], 1: [], 2: []}
for p in sorted(glob.glob(sys.argv[1] + '/pos_*.bin.zst')):
    if '.lat.' in p:
        continue
    t = m.load(p)
    d = np.zeros(t.n_nodes, int)
    for j in range(1, t.n_nodes):
        d[j] = d[t.parent[j]] + 1
    for i in range(t.n_nodes):
        ks = t.kids[i]
        if d[i] > 2 or len(ks) < 2 or not np.isnan(t.terminal[i]):
            continue
        v0 = t.log(i)[1][0]
        cv = np.array([1 - t.log(c)[1][0] for c in ks])
        out[d[i]].append((v0, cv.max(), cv.mean(), len(ks), cv[0]))
for k, rows in out.items():
    if not rows:
        continue
    a = np.array(rows)
    print(f'depth {k}: {len(a)} nodes, median kids {np.median(a[:,3]):.0f}; V0 - best child {np.mean(a[:,0]-a[:,1]):+.3f}, '
          f'V0 - first-found child {np.mean(a[:,0]-a[:,4]):+.3f}, V0 - mean child {np.mean(a[:,0]-a[:,2]):+.3f}; '
          f'share with best child above V0: {np.mean(a[:,1] > a[:,0]):.2f}')
