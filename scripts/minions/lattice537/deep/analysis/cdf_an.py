"""The --cdf head (gen 1356's cdf.pt) on the saved deep trees' root turns.

Per root turn: the CDF of the tier-1 target for the side to move after it, from its trunk
image; turned to the root mover (1 - X). Questions:
  A. sanity: fresh tier-1 value vs the saved first value; CDF mean vs that value.
  B. does the CDF spread predict how far a turn's value moves under search (32k mean, negamax)?
  C. at the root, does ranking turns by CDF mean / P(best) beat ranking by first value at
     predicting the 32k picks (negamax best, mean best)?
  D. does the root's own spread predict how late the 32k best turn is found (widen more)?"""
import sys, struct, numpy as np, torch, collections
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m
from minions_lattice_learner import CdfHead, CDF_BINS

D = '/home/matir/playground/data/models/minions/lattice537'
NET = D + '/nets/gen1356'
TREES = D + '/deep/run32k/trees'
f = open(D + '/deep/analysis/root_states.bin', 'rb')
head = None
thr = (np.arange(CDF_BINS) + 0.5) / CDF_BINS
A = collections.defaultdict(list)
C = collections.Counter(); Cn = 0
Dk = []
rng = np.random.default_rng(0)
while True:
    hb = f.read(12)
    if len(hb) < 12:
        break
    i, rows, tl = struct.unpack('<3I', hb)
    rec = np.frombuffer(f.read(rows * (8 + 2 * tl)), dtype=np.uint8).reshape(rows, 8 + 2 * tl)
    node = rec[:, :4].copy().view('<u4')[:, 0]
    v = rec[:, 4:8].copy().view('<f4')[:, 0]
    h = rec[:, 8:].copy().view('<f2').astype(np.float32)
    c = tl // 49
    if head is None:
        head = CdfHead(c)
        head.load_state_dict(torch.load(NET + '/cdf.pt', map_location='cpu'))
        head.eval()
    ok = ~np.isnan(v)
    with torch.no_grad():
        P = torch.sigmoid(head(torch.from_numpy(h[ok]).reshape(-1, c, 7, 7))).numpy()   # P(X > t_k), X for side to move
    P = np.minimum.accumulate(P, axis=1)            # monotone survival
    mean = P.mean(1)                                # E[X] (X in [0,1])
    pmf = -np.diff(np.concatenate([np.ones((len(P), 1)), P, np.zeros((len(P), 1))], 1), axis=1)  # mass per bin (65)
    mids = np.concatenate([[0], thr, [1]]); mids = (mids[:-1] + mids[1:]) / 2
    sd = np.sqrt(np.maximum((pmf * mids ** 2).sum(1) - (pmf * mids).sum(1) ** 2, 0))
    t = m.load(f'{TREES}/pos_{i:04d}.bin.zst')
    N = int(t.n_nodes)
    first = np.array([t.log(j)[1][0] for j in range(N)], dtype=np.float64)
    vm = first.copy()
    for j in range(N - 1, -1, -1):
        ks = t.kids[j]
        if ks and np.isnan(t.terminal[j]):
            vm[j] = (1 - vm[ks]).max()
    nodes = node[ok]; vv = v[ok]
    A['v_vs_first'].extend(zip(vv, first[nodes]))
    A['cdfmean_vs_v'].extend(zip(mean, vv))
    root = nodes == 0
    kid = ~root
    kn = nodes[kid]
    if kid.sum() < 5:
        continue
    # B: spread vs movement (root mover's view), turns with >= 16 visits
    for j, (nd, s_) in enumerate(zip(kn, sd[kid])):
        if t.n[nd] >= 16:
            A['sd_move_mean'].append((s_, (1 - t.q[nd]) - (1 - first[nd])))
            A['sd_move_negamax'].append((s_, (1 - vm[nd]) - (1 - first[nd])))
    # C: root ranking by first value, CDF mean, P(best) (independent samples from each turn's CDF)
    rv_first = 1 - first[kn]; rv_mean = 1 - mean[kid]
    U = rng.random((200, 1))
    samp = 1 - np.array([np.interp(U[:, 0], 1 - Pk[::-1], thr[::-1]) for Pk in P[kid]]).T   # 200 x kids, root mover
    pbest = np.bincount(samp.argmax(1), minlength=len(kn)) / 200
    best_neg = kn[np.argmax(1 - vm[kn])]; best_mean = kn[np.argmax(1 - t.q[kn])]
    for name, sc in (('first', rv_first), ('cdf_mean', rv_mean), ('p_best', pbest + 1e-6 * rv_mean)):
        o = kn[np.argsort(-sc)]
        for tgt, b in (('negamax', best_neg), ('mean', best_mean)):
            C[(name, tgt, 'top1')] += o[0] == b
            C[(name, tgt, 'top10')] += b in o[:10]
            C[(name, tgt, 'rank')] += int(np.where(o == b)[0][0]) + 1
    Cn += 1
    # D: root spread vs found order of the 32k best (by visits) and V0 - best
    r = np.array(t.kids[0]); b = int(np.argmax(t.n[r])) + 1
    if root.any():
        Dk.append((sd[root][0], b, len(r), first[0] - (1 - vm[r]).max()))

def corr(k):
    a = np.array(A[k], float); a = a[~np.isnan(a).any(1)]
    return np.corrcoef(a[:, 0], a[:, 1])[0, 1], len(a), a
print(f'{Cn} trees')
r, n, a = corr('v_vs_first'); print(f'A. fresh value vs saved first value: r {r:.4f} (n {n}), mean |diff| {np.abs(a[:,0]-a[:,1]).mean():.4f}')
r, n, a = corr('cdfmean_vs_v'); print(f'   CDF mean vs fresh value: r {r:.3f}, mean CDF {a[:,0].mean():.3f} vs value {a[:,1].mean():.3f}')
for k in ('sd_move_mean', 'sd_move_negamax'):
    r, n, a = corr(k)
    q = np.quantile(a[:, 0], [0, .25, .5, .75, 1])
    bins = [a[(a[:, 0] >= q[j]) & (a[:, 0] <= q[j + 1])] for j in range(4)]
    print(f'B. CDF sd vs {k[8:]} movement (first -> 32k): r {r:.3f}, r with |move| {np.corrcoef(a[:,0], np.abs(a[:,1]))[0,1]:.3f} (n {n}); by sd quartile: ' +
          ', '.join(f'sd {x[:,0].mean():.3f}: move {x[:,1].mean():+.3f} |move| {np.abs(x[:,1]).mean():.3f}' for x in bins))
print('C. root ranking -> the 32k best turn (top-1 / in top-10 / mean rank):')
for name in ('first', 'cdf_mean', 'p_best'):
    print('   ' + name.ljust(9) + '  '.join(f'{tgt}: {C[(name,tgt,"top1")]/Cn:.3f} / {C[(name,tgt,"top10")]/Cn:.3f} / {C[(name,tgt,"rank")]/Cn:.0f}' for tgt in ('negamax', 'mean')))
d = np.array(Dk)
print(f'D. root CDF sd vs found order of the 32k best: r {np.corrcoef(d[:,0], np.log(d[:,1]))[0,1]:.3f} (log order), vs root turns r {np.corrcoef(d[:,0], np.log(d[:,2]))[0,1]:.3f}, vs V0-best r {np.corrcoef(d[:,0], d[:,3])[0,1]:.3f}')
