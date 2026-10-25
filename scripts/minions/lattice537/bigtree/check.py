"""Sanity check of a large-tree run's harvested tier-2 records (t2h/) beside its base-path records (t2/)."""
import sys, numpy as np
sys.path.insert(0, '/home/matir/playground/python')
import minions_lattice_learner as L
d = sys.argv[1]
for sub in ('t2', 't2h'):
    r, k = L.load_t2([d], sub=sub)
    if len(r) == 0:
        print(sub, 'no records'); continue
    q, n = r['q'], r['n']
    kq = k['q']; kn = k['n']
    rec = np.repeat(np.arange(len(r)), r['kids'].astype(int))
    nkid_vis = np.bincount(rec, kn, len(r))
    print(f'{sub}: {len(r)} records, {len(k)} kids ({len(k)/len(r):.1f}/rec); n median {np.median(n):.0f} min {n.min():.0f} max {n.max():.0f}; '
          f'q mean {q[q>=0].mean():.3f} (no target {np.mean(q<0):.2f}); commitments made median {np.median(r["nn"]):.0f}')
    print(f'   kids with a target {np.mean(kq>=0):.2f}, kid target mean {kq[kq>=0].mean():.3f}; kid visits / node visits median {np.median(nkid_vis/np.maximum(n,1)):.2f}')
    if sub == 't2h':
        # max target vs best kid target (net values of the kids): how far the searched max sits above the net
        best = np.full(len(r), -1.0); np.maximum.at(best, rec, kq)
        ok = best >= 0
        print(f'   node max target - best kid net value: mean {(q[ok]-best[ok]).mean():+.3f} sd {(q[ok]-best[ok]).std():.3f}')
