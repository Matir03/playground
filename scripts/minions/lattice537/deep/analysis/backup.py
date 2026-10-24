"""Mean vs max backup on the saved trees (values are each node's first value = one net call).

1. Drift: for root children with >= 64 visits, the root mover's value after the first j of its
   visits under mean backup (running mean of its visit log) and under max backup (the
   opponent takes its best reply among those found by then; replies valued at their first value).
2. Root picks over the whole tree: mean backup = the search's own means; max backup = negamax
   over the found tree with leaves at their first value; power-mean p in between."""
import glob, sys, numpy as np, collections
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m

drift = collections.defaultdict(lambda: collections.defaultdict(list))
agree = collections.Counter()
vals = collections.defaultdict(list)
P = sys.argv[1]
files = [p for p in sorted(glob.glob(P + '/pos_*.bin.zst')) if '.lat.' not in p]
for p in files:
    t = m.load(p)
    N = int(t.n_nodes)
    first = np.array([t.log(i)[1][0] for i in range(N)], dtype=np.float64)   # for node's mover
    term = t.terminal
    # negamax / power-mean over the found tree, children before parents (creation order => parents first)
    def backup(pw):
        v = first.copy()
        for i in range(N - 1, -1, -1):
            ks = t.kids[i]
            if not ks or not np.isnan(term[i]):
                continue
            cv = 1 - v[ks]                         # for i's mover
            if pw == 'max':
                v[i] = cv.max()
            else:
                w = t.n[ks].astype(float)
                v[i] = (np.sum(w * cv ** pw) / w.sum()) ** (1 / pw)
        return v
    r = np.array(t.kids[0])
    if len(r) < 2:
        continue
    picks = {}
    picks['visits'] = r[np.argmax(t.n[r])]
    picks['mean'] = r[np.argmax(1 - t.q[r])]
    vm = backup('max'); picks['max'] = r[np.argmax(1 - vm[r])]
    for pw in (2, 4, 8):
        vp = backup(pw); picks[f'p{pw}'] = r[np.argmax(1 - vp[r])]
    picks['first'] = r[np.argmax(1 - first[r])]
    for a in picks:
        for b in picks:
            if a < b:
                agree[(a, b)] += picks[a] == picks[b]
    # how each pick scores under max backup and mean
    for a, c in picks.items():
        vals[a].append((1 - vm[c], 1 - t.q[c], t.n[c]))
    for c in r:
        if t.n[c] < 64 or not np.isnan(term[c]):
            continue
        g, lv = t.log(c)
        rv = 1 - lv.astype(float)
        reps = t.kids[c]
        # replies with the visit index (in c's log) at which they were found
        idx = np.searchsorted(g, [t.log(x)[0][0] for x in reps])
        for j in (1, 4, 16, 64):
            drift['mean'][j].append(rv[:j].mean() - rv[0])
            seen = [x for x, k in zip(reps, idx) if k < j]
            mx = min([first[x] for x in seen]) if seen else rv[0]   # root mover: opponent picks min
            drift['max'][j].append(mx - rv[0])
print(len(files), 'trees')
print('root mover value after j visits minus first value (children with >= 64 visits):')
for j in (1, 4, 16, 64):
    print(f'  j={j:3d}: mean backup {np.mean(drift["mean"][j]):+.3f}   max backup {np.mean(drift["max"][j]):+.3f}')
print('root pick agreement (fraction of trees):')
names = ['visits', 'mean', 'p2', 'p4', 'p8', 'max', 'first']
for a in names:
    print('  ' + a.ljust(7) + ' '.join(f'{agree[tuple(sorted((a, b)))] / len(files):5.2f}' if a != b else '   - ' for b in names))
print('  cols:', ' '.join(n.ljust(5) for n in names))
print('each pick: mean over trees of its max-backup value / mean-backup value / visits:')
for a in names:
    x = np.array(vals[a]); print(f'  {a:7s} {x[:,0].mean():.3f} / {x[:,1].mean():.3f} / {np.median(x[:,2]):.0f}')
