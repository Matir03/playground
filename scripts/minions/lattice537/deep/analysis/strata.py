"""The deep-tree findings split by how many distinct attack plans a position has
(distinct attack-complete lattice nodes among its root turns).

Per stratum: root turns, the value gap (V0 - best / first-found / mean turn), the mean-backup
drift of root turns, the attack plan's share of value variance, and root-pick agreement
between visits / mean / power-mean p4 / negamax."""
import glob, sys, numpy as np, collections
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m

NONE = 2**32 - 1
rows = []
for p in sorted(glob.glob(sys.argv[1] + '/pos_*.bin.zst')):
    if '.lat.' in p:
        continue
    t = m.load(p)
    N = int(t.n_nodes)
    r = np.array(t.kids[0])
    if len(r) < 2:
        continue
    first = np.array([t.log(i)[1][0] for i in range(N)], dtype=np.float64)
    def backup(pw):
        v = first.copy()
        for i in range(N - 1, -1, -1):
            ks = t.kids[i]
            if not ks or not np.isnan(t.terminal[i]):
                continue
            cv = 1 - v[ks]
            if pw == 'max':
                v[i] = cv.max()
            else:
                w = np.array([len(t.log(k)[0]) for k in ks], float)
                v[i] = ((np.sum(w * cv ** pw) + first[i] ** pw) / (w.sum() + 1)) ** (1 / pw)
        return v
    vm, v4 = backup('max'), backup(4)
    g0 = t.nodes['pre0'][r]
    plans = len(set(g0[g0 != NONE].tolist())) if (g0 != NONE).any() else 1
    cv = 1 - first[r]
    v0 = first[0]
    # attack plan's share of first-value variance
    ok = g0 != NONE
    eta = np.nan
    if ok.sum() > 5 and plans > 1:
        x, gg = cv[ok], g0[ok]
        mu = x.mean(); tot = ((x - mu) ** 2).sum()
        eta = sum((gg == k).sum() * (x[gg == k].mean() - mu) ** 2 for k in set(gg.tolist())) / tot if tot > 0 else np.nan
    # mean-backup drift of root turns with >= 16 visits
    dr = [np.mean(1 - t.log(c)[1][:16]) - (1 - t.log(c)[1][0]) for c in r if t.n[c] >= 16 and np.isnan(t.terminal[c])]
    pk = {'visits': r[np.argmax(t.n[r])], 'mean': r[np.argmax(1 - t.q[r])], 'p4': r[np.argmax(1 - v4[r])], 'max': r[np.argmax(1 - vm[r])]}
    rows.append(dict(plans=plans, kids=len(r), gap_best=v0 - cv.max(), gap_first=v0 - cv[0], gap_mean=v0 - cv.mean(), eta=eta,
                     drift=np.mean(dr) if dr else np.nan, pk=pk, flat=int((1 - vm[r] >= (1 - vm[r]).max() - 0.02).sum())))
P = np.array([x['plans'] for x in rows])
print(len(rows), 'trees; attack plans per position: quantiles', np.quantile(P, [.1, .25, .5, .75, .9]), 'max', P.max())
strata = [('1 plan', P == 1), ('2-3 plans', (P >= 2) & (P <= 3)), ('4-9 plans', (P >= 4) & (P <= 9)), ('10+ plans', P >= 10)]
for name, msk in strata:
    S = [x for x, k in zip(rows, msk) if k]
    if not S:
        continue
    f = lambda k: np.nanmean([x[k] for x in S])
    ag = lambda a, b: np.mean([x['pk'][a] == x['pk'][b] for x in S])
    print(f'{name:10s} n={len(S):3d}: root turns {np.median([x["kids"] for x in S]):5.0f} | V0-best {f("gap_best"):+.3f} V0-first {f("gap_first"):+.3f} V0-mean {f("gap_mean"):+.3f} | '
          f'drift@16 {f("drift"):+.3f} | plan share of variance {f("eta"):.2f} | turns within 0.02 of negamax best {np.median([x["flat"] for x in S]):.0f} | '
          f'agree mean/max {ag("mean","max"):.2f} mean/p4 {ag("mean","p4"):.2f} visits/mean {ag("visits","mean"):.2f}')
