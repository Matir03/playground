"""How much of a root turn's value is set by its plan prefix?

Root turns are grouped by their attack-complete lattice node (pre0) and by their
attack-and-move-complete node (pre1). For each value -- the first value (one net call
after the turn), the 32k mean, and negamax over the found tree -- the share of the
between-turn variance explained by the group (eta^2, within positions), and how a
turn's value is predicted by its group-mates' (leave-one-out group mean)."""
import glob, sys, numpy as np, collections
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m

NONE = 2**32 - 1
acc = collections.defaultdict(lambda: [0.0, 0.0, 0])      # (value, level) -> [ss_between, ss_total, n]
loo = collections.defaultdict(list)
sizes = collections.defaultdict(list)
files = [p for p in sorted(glob.glob(sys.argv[1] + '/pos_*.bin.zst')) if '.lat.' not in p]
for p in files:
    t = m.load(p)
    N = int(t.n_nodes)
    first = np.array([t.log(i)[1][0] for i in range(N)], dtype=np.float64)
    vm = first.copy()
    for i in range(N - 1, -1, -1):
        ks = t.kids[i]
        if ks and np.isnan(t.terminal[i]):
            vm[i] = (1 - vm[ks]).max()
    r = np.array(t.kids[0])
    if len(r) < 20:
        continue
    vals = {'first': 1 - first[r], 'mean32k': 1 - t.q[r], 'negamax': 1 - vm[r]}
    pre = {'attacks': t.nodes['pre0'][r], 'attacks+moves': t.nodes['pre1'][r]}
    for lv, g in pre.items():
        ok = g != NONE
        if ok.sum() < 20:
            continue
        cnt = collections.Counter(g[ok].tolist())
        sizes[lv].append((len(cnt), ok.sum()))
        for vn, v in vals.items():
            x, gg = v[ok], g[ok]
            mu = x.mean()
            gm = {k: x[gg == k].mean() for k in cnt}
            acc[(vn, lv)][0] += sum(cnt[k] * (gm[k] - mu) ** 2 for k in cnt)
            acc[(vn, lv)][1] += ((x - mu) ** 2).sum()
            acc[(vn, lv)][2] += len(x)
            # leave-one-out group mean vs own value, groups of >= 2
            for k in cnt:
                if cnt[k] < 2:
                    continue
                xs = x[gg == k]
                l1 = (xs.sum() - xs) / (len(xs) - 1)
                loo[(vn, lv)].extend(zip(xs - mu, l1 - mu))
print(len(files), 'trees')
for lv in ('attacks', 'attacks+moves'):
    s = np.array(sizes[lv])
    print(f'{lv}: median {np.median(s[:,0]):.0f} groups over median {np.median(s[:,1]):.0f} root turns (median group size {np.median(s[:,1]/s[:,0]):.1f})')
    for vn in ('first', 'mean32k', 'negamax'):
        b, tt, n = acc[(vn, lv)]
        a = np.array(loo[(vn, lv)])
        c = np.corrcoef(a[:, 0], a[:, 1])[0, 1] if len(a) > 2 else float('nan')
        print(f'   {vn:8s}: group explains {b / tt:.2f} of the variance; corr(own, group-mates) {c:.2f} over {len(a)} turns')
