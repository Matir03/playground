"""Tier-1 turn prior from tier 2's own numbers (2026-11-03, user: proper t1 priors incl. the total prior of unvisited
turns; tier 2 unchanged = qprp2). Tier 2's lattice is order-free: an expanded node has per-variable conditionals
(each variable's choices sum to 1). Turn prior = the random-order walk: P(root) = 1, P flows to each kid as
P(parent) / (#variables at parent) * p(choice | parent); dead kids lose their mass; mass at unexpanded inner nodes is the
UNVISITED (not yet generated) prior mass. On saved deep trees (32k visits, root lattice): per root tier-1 child, its
prior P(turn) vs its deep value (shrink-to-own max). Reports:
  - concordance (pairwise, children with >= MINV visits) of log P vs deep value, and of the child's 1-ply value;
  - where the best child ranks under the prior; generated vs unvisited mass;
  - temperature T fitting the best child as a draw from softmax(log P / T) over the children (max log-likelihood).
Env: TREES, NTREES, MINV (4).
"""
import glob, os, sys, collections
import numpy as np

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/run32k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
MINV = int(os.environ.get("MINV", 4))
NONE = 0xFFFFFFFF


def turn_prior(lat):
    """Random-order walk mass per lattice node (sinks: turn prior; unexpanded inner: unvisited mass)."""
    m = len(lat.nodes)
    indeg = np.zeros(m, np.int64)
    kids = [lat.kids(j) for j in range(m)]
    for j in range(m):
        for c in kids[j]["node"]:
            if c != NONE:
                indeg[c] += 1
    P = np.zeros(m)
    P[0] = 1.0
    lost = 0.0
    q = [0]
    while q:
        j = q.pop()
        k = kids[j]
        if len(k) and lat.nodes["expanded"][j]:
            nv = len(set(k["var"].tolist()))
            for var, dead, lp, c in zip(k["var"], k["dead"], k["logp"], k["node"]):
                f = P[j] / nv * np.exp(lp)
                if dead or c == NONE:
                    if dead:
                        lost += f
                    else:
                        P[m - 1] += 0  # unexpanded kid: counted below as frontier
                    continue
                P[c] += f
            # mass to unexpanded kid edges (no node yet) is unvisited
        for c in k["node"]:
            if c != NONE:
                indeg[c] -= 1
                if indeg[c] == 0:
                    q.append(int(c))
    # unvisited mass: flowing into kid slots with no node, plus mass held at unexpanded inner nodes
    unv = 0.0
    for j in range(m):
        k = kids[j]
        if len(k) and lat.nodes["expanded"][j]:
            nv = len(set(k["var"].tolist()))
            sel = (k["node"] == NONE) & (k["dead"] == 0)
            unv += P[j] / nv * np.exp(k["logp"][sel]).sum()
        elif lat.nodes["kind"][j] == 0:
            unv += P[j]
    return P, unv, lost


def concord(x, y):
    n, s = 0, 0.0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if y[i] == y[j]:
                continue
            n += 1
            s += 1.0 if (x[i] - x[j]) * (y[i] - y[j]) > 0 else 0.5 if x[i] == x[j] else 0.0
    return s, n


TS = [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 1e9]
cP = [0.0, 0]; c1 = [0.0, 0]
ranks, gen_mass, unv_mass, lost_mass, best_mass, ll = [], [], [], [], [], np.zeros(len(TS))
nk_all, top1_prior, top1_v1 = [], 0, 0
used = 0
for path in files:
    lp = path.replace(".bin.zst", ".lat.bin.zst")
    if not os.path.exists(lp):
        continue
    t = mt.load(path)
    L = mt.load_lattices(lp)
    if 0 not in L:
        continue
    lat = L[0]
    N = int(t.n_nodes)
    n = t.n.astype(np.int64)
    logs = [t.log(j) for j in range(N)]
    own = np.array([lg[1][0] if len(lg[1]) else np.nan for lg in logs])
    v = own.copy()
    for j in range(N - 1, -1, -1):
        if not np.isnan(t.terminal[j]):
            v[j] = t.terminal[j]
        elif t.kids[j]:
            v[j] = max((n[c] * (1 - v[c]) + own[j]) / (n[c] + 1) for c in t.kids[j])
    P, unv, lost = turn_prior(lat)
    sink = t.nodes["sink"]
    ks = [c for c in t.kids[0] if n[c] >= MINV]
    if len(ks) < 3:
        continue
    used += 1
    allk = list(t.kids[0])
    pr_all = np.array([P[sink[c]] for c in allk])
    gen_mass.append(pr_all.sum()); unv_mass.append(unv); lost_mass.append(lost)
    val = np.array([1 - v[c] for c in ks])          # deep value, root mover
    v1 = np.array([1 - own[c] for c in ks])         # 1-ply (first) value
    pr = np.log(np.maximum([P[sink[c]] for c in ks], 1e-300))
    s, k = concord(pr, val); cP[0] += s; cP[1] += k
    s, k = concord(v1, val); c1[0] += s; c1[1] += k
    b = int(np.argmax(val))
    ranks.append(int((pr > pr[b]).sum()) + 1)
    best_mass.append(float(np.exp(pr[b])))
    top1_prior += int(np.argmax(pr) == b); top1_v1 += int(np.argmax(v1) == b)
    nk_all.append(len(allk))
    # best child among ALL generated children as a softmax draw (children below MINV kept with their deep value)
    allv = np.array([1 - v[c] for c in allk]); bb = int(np.argmax(np.where(n[allk] >= MINV, allv, -1)))
    lpa = np.log(np.maximum(pr_all, 1e-300))
    for i, tt in enumerate(TS):
        z = lpa / tt
        ll[i] += z[bb] - (np.log(np.exp(z - z.max()).sum()) + z.max())
print(f"{used} trees (root lattice, children >= {MINV} visits; {np.mean(nk_all):.0f} root children on average)")
print(f"concordance with deep value: log prior {cP[0]/cP[1]:.3f}  1-ply value {c1[0]/c1[1]:.3f}  (pairs {cP[1]})")
r = np.array(ranks)
print(f"best child's rank under the prior: median {np.median(r):.0f}, top-1 {np.mean(r==1):.3f}, top-5 {np.mean(r<=5):.3f}, top-20 {np.mean(r<=20):.3f}; "
      f"1-ply value top-1 {top1_v1/used:.3f}")
print(f"mass: generated turns {np.mean(gen_mass):.3f} (median {np.median(gen_mass):.3f}), unvisited {np.mean(unv_mass):.3f}, dead {np.mean(lost_mass):.3f}; "
      f"best child's prior median {np.median(best_mass):.2e}")
print("best-child log-lik per tree by temperature: " + ", ".join(f"T{tt:g} {ll[i]/used:.2f}" for i, tt in enumerate(TS)))
