"""Calibration for the large-tree self-play plan, from the saved 32k-visit deep trees (mean-backup searches).

A. Tier-1 node visit counts: per tree, nodes with >= k visits; mass just above vs just below a cutoff.
B. Max-backup value vs visits: for nodes with large final visits, rebuild the max-backup value as of the
   moment the node had n visits (children created by then, each valued the same way, leaves at their own net
   value) and compare with its value at the end (and the negamax at 32k). Mean error = the max(noise) bias.
C. Commitments per complete turn (root lattice sinks) -> the number of base moves per turn.
D. Root-lattice (tier-2) nodes with >= k tier-1 visits below them."""
import glob, sys, collections, numpy as np
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m

import os
T = os.environ.get('TREES', '/home/matir/playground/data/models/minions/lattice537/deep/run32k/trees')
files = [p for p in sorted(glob.glob(T + '/pos_*.bin.zst')) if '.lat.' not in p][:int(sys.argv[1]) if len(sys.argv) > 1 else 80]
K = [50, 100, 200, 400, 800, 1600, 3200]
cnt = collections.defaultdict(list)
err = collections.defaultdict(list)
merr = collections.defaultdict(list)
nsamp = [25, 50, 100, 200, 400, 800, 1600, 3200]
commits, t2cnt = [], collections.defaultdict(list)
rng = np.random.default_rng(0)
for p in files:
    t = m.load(p)
    N = int(t.n_nodes)
    n = t.n.astype(np.int64)
    for k in K:
        cnt[k].append(int((n >= k).sum()))
    cnt['below200'].append(int(((n >= 150) & (n < 200)).sum())); cnt['above200'].append(int(((n >= 200) & (n < 250)).sum()))
    # per-node: creation time, own net value, visit times
    logs = [t.log(j) for j in range(N)]
    born = np.array([lg[0][0] if len(lg[0]) else 0 for lg in logs])
    own = np.array([lg[1][0] if len(lg[1]) else np.nan for lg in logs], dtype=np.float64)
    times = [np.asarray(lg[0]) for lg in logs]
    term = t.terminal
    MINV = int(os.environ.get('MINV', 1))
    def vmax(j, Tm, memo, minv=1):
        # max over children with >= minv visits by time Tm (else the node's own net value)
        if j in memo:
            return memo[j]
        if not np.isnan(term[j]):
            v = float(term[j])
        else:
            ks = [c for c in t.kids[j] if born[c] <= Tm and np.searchsorted(times[c], Tm, 'right') >= minv]
            v = max(1 - vmax(c, Tm, memo, minv) for c in ks) if ks else own[j]
        memo[j] = v
        return v
    final = {}
    big = [j for j in range(N) if n[j] >= int(os.environ.get("BIG", 6400)) and np.isnan(term[j])]
    if os.environ.get('DEPTH1'):
        # the root's own turns, valued for the ROOT mover (1 - the turn's value for its mover)
        big = [j for j in t.kids[0] if n[j] >= int(os.environ.get("BIG", 1600)) and np.isnan(term[j])]
    for j in big[:6]:
        vf = vmax(j, 10**9, {})
        sg = -1.0 if os.environ.get('DEPTH1') else 1.0
        vals = np.array(logs[j][1], dtype=np.float64)
        for s in nsamp:
            if s >= n[j] / 2:
                continue
            Tm = times[j][s - 1]
            err[s].append(sg * (vmax(j, Tm, {}, MINV) - vf))
            merr[s].append(sg * (vals[:s].mean() - vf))
    # C/D: root lattice
    try:
        L = m.load_lattices(p.replace('.bin.zst', '.lat.bin.zst'))
    except Exception:
        L = {}
    if 0 in L:
        lat = L[0]
        r = t.kids[0]
        keys = []
        for c in r:
            cm = [(v, cc) for v, cc in t.commits(c) if v < 64]
            commits.append(len(cm)); keys.append(dict(cm))
        nodes = lat.nodes
        rv = n[np.array(r)]
        PER = 10
        for jn in range(len(nodes)):
            mask = int(nodes['mask'][jn])
            vars_ = [v for v in range(64) if mask >> v & 1]
            if not vars_:
                continue
            packed = nodes['packed'][jn]
            want = {v: (int(packed[v // PER]) >> (6 * (v % PER))) & 63 for v in vars_}
            below = sum(int(rv[a]) for a, kd in enumerate(keys) if all(kd.get(v) == c for v, c in want.items()))
            d = min(len(vars_) // 3, 4)
            t2cnt[(d, 'all')].append(1)
            for k in (50, 200, 800):
                if below >= k:
                    t2cnt[(d, k)].append(1)
print(len(files), 'trees (32k tier-1 visits each)')
print('A. tier-1 nodes per tree with >= k visits:', ', '.join(f'{k}: {np.mean(cnt[k]):.0f}' for k in K))
print(f'   just below 200 (150-199): {np.mean(cnt["below200"]):.1f}/tree, just above (200-249): {np.mean(cnt["above200"]):.1f}/tree')
print('B. max-backup value at n visits minus its value at the end (nodes with >= 6400 final visits):')
for s in nsamp:
    e = np.array(err[s])
    if len(e) > 5:
        me = np.array(merr[s])
        print(f'   n={s:5d}: max bias {e.mean():+.3f} rmse {np.sqrt((e**2).mean()):.3f} | mean-of-visits bias {me.mean():+.3f} rmse {np.sqrt((me**2).mean()):.3f}  (nodes {len(e)})')
c = np.array(commits)
print(f'C. commitments per complete turn: mean {c.mean():.1f}, median {np.median(c):.0f}, p90 {np.percentile(c, 90):.0f}')
print('D. root-lattice nodes per tree with >= k tier-1 visits below (by commitments made /3):')
ntree = sum(1 for p in files)
for d in range(5):
    a = len(t2cnt[(d, 'all')]) / ntree
    print(f'   {3*d}-{3*d+2}: expanded {a:.0f}/tree, >=50 {len(t2cnt[(d,50)])/ntree:.0f}, >=200 {len(t2cnt[(d,200)])/ntree:.0f}, >=800 {len(t2cnt[(d,800)])/ntree:.0f}')
