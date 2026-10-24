"""Back-filled tier-2 targets from the tier-1 search (the implicit lattice).

For each saved tree's ROOT lattice: every lattice node K reached by a kid gets the target
max over the found root turns c containing K's commitments of c's value (root mover; the
32k mean, or negamax over the found tree). Compared with the tier-2 net's own value for that
node (the kid value its parent stored), by stage (number of commitments made). Also: how many
lattice nodes have any found turn below them."""
import glob, sys, numpy as np, collections
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m

PER, WORDS = 10, 7
T = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 100
files = [p for p in sorted(glob.glob(T + '/pos_*.bin.zst')) if '.lat.' not in p][:limit]
acc = collections.defaultdict(list)
cover = collections.Counter()
for p in files:
    t = m.load(p)
    L = m.load_lattices(p.replace('.bin.zst', '.lat.bin.zst'))
    if 0 not in L:
        continue
    lat = L[0]
    N = int(t.n_nodes)
    first = np.array([t.log(j)[1][0] for j in range(N)], dtype=np.float64)
    vm = first.copy()
    for j in range(N - 1, -1, -1):
        ks = t.kids[j]
        if ks and np.isnan(t.terminal[j]):
            vm[j] = (1 - vm[ks]).max()
    r = t.kids[0]
    if len(r) < 5:
        continue
    ch = np.full((len(r), 64), 255, np.int16)
    for a, c in enumerate(r):
        for v, cc in t.commits(c):
            if v < 64:
                ch[a, v] = cc
    val = {'mean32k': 1 - t.q[np.array(r)], 'negamax': 1 - vm[np.array(r)], 'first': 1 - first[np.array(r)]}
    nodes = lat.nodes
    # the net's value for node j: the kid entry pointing to it
    kv = np.full(len(nodes), np.nan)
    kn = lat._kids['node']; kvv = lat._kids['v']
    ok = kn != 2**32 - 1
    kv[kn[ok]] = kvv[ok]
    for j in range(len(nodes)):
        if np.isnan(kv[j]):
            continue
        mask = int(nodes['mask'][j])
        vars_ = [v for v in range(64) if mask >> v & 1]
        if not vars_:
            continue
        packed = nodes['packed'][j]
        want = np.array([(int(packed[v // PER]) >> (6 * (v % PER))) & 63 for v in vars_])
        hit = (ch[:, vars_] == want[None, :]).all(1)
        d = len(vars_)
        cover[(min(d, 12), hit.any())] += 1
        if not hit.any():
            continue
        for vn, x in val.items():
            acc[(vn, min(d // 3, 4))].append((kv[j], x[hit].max(), hit.sum()))
print(len(files), 'trees')
tot = collections.Counter()
for (d, h), c in cover.items():
    tot[d] += c
print('lattice nodes with a net value, share with a found turn below, by commitments made:',
      ', '.join(f'{d}: {cover[(d, True)] / tot[d]:.2f} of {tot[d]}' for d in sorted(tot)))
for vn in ('mean32k', 'negamax', 'first'):
    print(f'target = max of {vn} over found turns below:')
    for b in range(5):
        a = np.array(acc[(vn, b)])
        if len(a) < 10:
            continue
        print(f'   commitments {3*b}-{3*b+2}{"+" if b == 4 else ""}: n {len(a)}, net value mean {a[:,0].mean():.3f} vs target {a[:,1].mean():.3f}, '
              f'corr {np.corrcoef(a[:,0], a[:,1])[0,1]:.3f}, mean |diff| {np.abs(a[:,0]-a[:,1]).mean():.3f}, turns below median {np.median(a[:,2]):.0f}')
