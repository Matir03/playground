"""Why root turns' values rise with visits: opponent replies by the order widening found them.

For root children with >= 64 visits: each reply's first value (for the replying side) by its
found order, and the child's running mean (root mover) after 1, 4, 16, 64 visits."""
import glob, sys, numpy as np, collections
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m

by_k = collections.defaultdict(list)     # reply found order -> replier's first value, minus the child's first reply's
run = collections.defaultdict(list)
share_new = []
for p in sorted(glob.glob(sys.argv[1] + '/pos_*.bin.zst')):
    if '.lat.' in p:
        continue
    t = m.load(p)
    for c in t.kids[0]:
        if t.n[c] < 64 or not np.isnan(t.terminal[c]):
            continue
        reps = t.kids[c]
        if len(reps) < 8:
            continue
        f0 = t.log(reps[0])[1][0]
        for k, rp in enumerate(reps, 1):
            by_k[min(k, 512)].append(t.log(rp)[1][0] - f0)
        g, v = t.log(c)
        rv = 1 - v                       # root mover
        cm = np.cumsum(rv) / np.arange(1, len(rv) + 1)
        for j in (1, 4, 16, 64):
            run[j].append(cm[j - 1] - cm[0])
        share_new.append(len(reps) / (t.n[c] - 1))
print('replies per child visit (fraction of child visits that widened):', np.round(np.median(share_new), 3))
print('reply k first value (replier) minus reply 1, mean over children:')
for k in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256):
    if by_k[k]:
        print(f'  k={k:4d}: {np.mean(by_k[k]):+.3f} (n={len(by_k[k])})')
print('child running mean (root mover) minus its first value, after j visits:')
for j in (1, 4, 16, 64):
    print(f'  j={j:3d}: {np.mean(run[j]):+.3f}')
