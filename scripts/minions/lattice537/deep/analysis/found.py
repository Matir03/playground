"""When is the deep search's best root turn found, and what did it look like then?

For each tree: the 32k-visit best root child (most visits), its found order k* (1 = first
turn widening found), the root visit that found it, its first value's rank among the
siblings found by then, and whether the 800-visit search would have found it
(k* <= ceil(16 sqrt(800)) = 453)."""
import glob, sys, numpy as np
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m

rows = []
for p in sorted(glob.glob(sys.argv[1] + '/pos_*.bin.zst')):
    if '.lat.' in p:
        continue
    t = m.load(p)
    r = np.array(t.kids[0])
    if len(r) < 2:
        continue
    n = t.n[r].astype(float)
    v = 1 - t.q[r]                      # final mean, root mover
    first = np.array([1 - t.log(c)[1][0] for c in r])
    order = np.argsort([t.nodes['found'][c] for c in r])  # r is already in found order
    b = int(np.argmax(n))
    k = b + 1
    rank_then = int((first[:k] > first[b]).sum()) + 1      # rank of its first value among siblings found by then
    # top-5 by final visits: their found orders
    top = np.argsort(-n)[:5] + 1
    rows.append(dict(kids=len(r), k=k, fv=int(t.nodes['found_visit'][r[b]]), share=n[b] / n.sum(), v=v[b], first=first[b],
                     rank_then=rank_then, top5=top, within800=k <= 453, firstbest_rank=int((first > first[b]).sum()) + 1))
R = rows
print(f'{len(R)} trees')
k = np.array([x['k'] for x in R]); kids = np.array([x['kids'] for x in R])
print('root turns found: median', np.median(kids), 'quantiles', np.quantile(kids, [.1, .5, .9]))
print('best turn found order k*: quantiles', np.quantile(k, [.1, .25, .5, .75, .9]), ' k*/kids median', np.median(k / kids).round(3))
print('best found within the first 453 (800-visit PW):', np.mean([x['within800'] for x in R]).round(3))
for lim in (16, 64, 128, 256):
    print(f'  best found within first {lim}:', np.mean(k <= lim).round(3))
print('best turn visit share: median', np.median([x['share'] for x in R]).round(3))
fr = np.array([x['rank_then'] for x in R])
print('best turn first-value rank among siblings found by then: quantiles', np.quantile(fr, [.25, .5, .75, .9]))
print('  ... rank 1 (it looked best when found):', np.mean(fr == 1).round(3), ' top 5:', np.mean(fr <= 5).round(3))
gap = np.array([x['v'] - x['first'] for x in R])
print('best turn final - first value: mean', gap.mean().round(3), 'sd', gap.std().round(3))
