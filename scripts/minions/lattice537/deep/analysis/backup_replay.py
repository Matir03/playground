"""Offline replay of tier-1 backup rules on saved max-backup trees (2026-10-25: which backup is unbiased?).

Criterion: an unbiased estimator is a martingale under further search -- its expected change from the moment a node
had s visits to the end of the search (16k root visits) is zero, whatever the node's depth and search shape. For each
evaluation node (large final visits) and s, every rule's value is rebuilt from the subtree as it stood then (children
created by then, visit counts by then, leaves at their own net value) and compared with the same rule at the end.

Rules (each node's value for its own mover; a child's value enters its parent as 1 - v):
  max1      max over children
  max16     max over children with >= 16 visits (else the node's own net value)
  mean      the mean of the values backed up through the node so far (mean backup)
  clark:a:r Bayesian E[max]: child c ~ N(mu_c, sd_c^2), sd_c = a / sqrt(n_c) for a leaf-valued child (its own net
            value, n_c = its visits), and the propagated Clark sd otherwise (floored at a / sqrt(n_c)); siblings'
            errors correlated r; folded in decreasing-mean order with Clark's moment matching.
Output: bias (mean drift) and RMSE per rule and s, by depth and by number of children.
"""
import glob, math, os, sys, collections
import numpy as np

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as m

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
S = [int(x) for x in os.environ.get("S", "50,100,200,400,800,1600").split(",")]
BIG = int(os.environ.get("BIG", 3200))
PER_DEPTH = int(os.environ.get("PER_DEPTH", 4))
CLARK = [(float(a), float(r)) for a, r in (x.split(":") for x in os.environ.get("CLARK", "0.05:0,0.1:0,0.1:0.5,0.2:0.5").split(","))]
MINV = [int(x) for x in os.environ.get("MINV", "4,8").split(",")]
SHRINK = [int(x) for x in os.environ.get("SHRINK", "4,16,64").split(",")]
# shrk:b:k -- n0 = b + k ln(1 + children); shrd:a:b -- n0 = a at the tree root, b below.
SHRK = [tuple(float(y) for y in x.split(":")) for x in os.environ.get("SHRK", "0:0.5,0:1,1:0.5,1:1,2:0.5").split(",") if x]
SHRD = [tuple(float(y) for y in x.split(":")) for x in os.environ.get("SHRD", "2:1,1:2,4:1,2:4").split(",") if x]
# shmax:m:b:k -- the asymptotically consistent version: thin children shrink toward the ESTABLISHED max (the max over
# children with >= m visits, else the node's own net value) with n0 = b + k ln(1 + children).
SHMAX = [tuple(float(y) for y in x.split(":")) for x in os.environ.get("SHMAX", "8:1:0.5,16:1:0.5,8:0:1,16:0:1,4:1:0.5").split(",") if x]
# bsmed:s / bsmean:s -- propagated distributions (Baum & Smith; the user's 2026-10-25 refutation-balance idea): each
# leaf (no children yet) is logit-normal around its own net value with sd s (logit units), a terminal a step; a node's
# CDF for its mover is the product of its children's (independent: P(max <= t) = prod P(child value for us <= t)).
# bsmed = the median (the threshold equally likely to be refuted up or down), bsmean = the mean.
# With a widening pseudo-node (bsmed:s:m:r; user 2026-10-25): every inner node has one more child, standing for the
# turns not proposed yet -- the best of its next m proposals, each distributed as its last r proposals' net values
# (logit-normal, sd s, around each), so the falling quality of later proposals is in its distribution. In a search
# it is the widening action. m = 0: no pseudo-node.
BS = [tuple(float(y) for y in x.split(":")) for x in os.environ.get("BS", "0.15:0:8,0.3:0:8,0.15:2:8,0.15:8:8,0.15:32:8,0.3:2:8,0.3:8:8,0.15:8:32").split(",") if x]
# pib:c -- the user's pi-bar backup (2026-10-29; Grill et al. 2020, arXiv 2007.12509): pi-bar = argmax_y q.y -
# lambda_N KL(pi, y), lambda_N = c sqrt(N) / (|A| + N), pi uniform over the children found (production's prior); a
# node's value is the weighted mean of its own net value (weight 1) and its children's values, a thin child (no
# visits beyond its creation) weighing min(1, N pi-bar_a), a fuller child its effective count (1 + its children's
# weights, recursively).
PIB = [float(x) for x in os.environ.get("PIB", "0.5,1,2.5,10").split(",") if x]
GRID = np.linspace(0.00625, 0.99375, 159)
LGRID = np.log(GRID) - np.log1p(-GRID)
RULES = ["max1", "max16", "mean"] + [f"shmax:{a:g}:{b:g}:{c:g}" for a, b, c in SHMAX]
RULES += [f"bsmed:{a:g}:{w:g}:{d:g}" for a, w, d in BS] + [f"bsmean:{a:g}:{w:g}:{d:g}" for a, w, d in BS]
RULES += [f"pib:{c:g}" for c in PIB]
RULES += [f"max{v}" for v in MINV] + [f"shrk:{b:g}:{k:g}" for b, k in SHRK] + [f"shrd:{a:g}:{b:g}" for a, b in SHRD] + [f"shrown:{n}" for n in SHRINK] + [f"shrmean:{n}" for n in SHRINK] + [f"clark:{a}:{r}" for a, r in CLARK]

SQ2 = math.sqrt(2.0)


def bs_leaf(v, sd, shift=0.0):
    v = min(max(v, 1e-4), 1 - 1e-4)
    z = (LGRID - (math.log(v) - math.log1p(-v) + shift)) / sd
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def bs_stats(F):
    """Median and mean of a CDF on GRID."""
    k = int(np.searchsorted(F, 0.5))
    med = GRID[min(k, len(GRID) - 1)]
    pdf = np.diff(np.concatenate([[0.0], F, [1.0]]))
    mean = float((pdf * np.concatenate([GRID, [1.0]])).sum())
    return float(med), mean


def pibar(q, prior, lam):
    """Grill et al.'s pi-bar: lam * prior / (alpha - q) summing to 1, by bisection on alpha."""
    lo = float(np.max(q + lam * prior))
    hi = float(np.max(q)) + lam
    for _ in range(50):
        a = 0.5 * (lo + hi)
        if (lam * prior / np.maximum(a - q, 1e-12)).sum() > 1:
            lo = a
        else:
            hi = a
    p = lam * prior / np.maximum(0.5 * (lo + hi) - q, 1e-12)
    return p / p.sum()


def phi(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def Phi(x):
    return 0.5 * (1 + math.erf(x / SQ2))


def clark_max(items, r):
    """E and sd of the max of correlated Gaussians [(mu, sd)], folded pairwise (Clark 1961)."""
    items = sorted(items, key=lambda x: -x[0])
    mu, sd = items[0]
    for m2, s2 in items[1:]:
        th2 = sd * sd + s2 * s2 - 2 * r * sd * s2
        if th2 <= 1e-12:
            mu, sd = max(mu, m2), max(sd, s2)
            continue
        th = math.sqrt(th2)
        a = (mu - m2) / th
        P, p = Phi(a), phi(a)
        e1 = mu * P + m2 * (1 - P) + th * p
        e2 = (mu * mu + sd * sd) * P + (m2 * m2 + s2 * s2) * (1 - P) + (mu + m2) * th * p
        mu, sd = e1, math.sqrt(max(e2 - e1 * e1, 0.0))
    return mu, sd


acc = collections.defaultdict(list)  # (rule, s, depth bucket, k bucket) -> drifts
rows = collections.defaultdict(list)  # (rule, s) -> (value at s, own net value, refs at the end...)
REFS = ["max1", "max16", "max8"]
picks = collections.defaultdict(list)  # (rule, s) -> pick regret at the root
for p in files:
    t = m.load(p)
    N = int(t.n_nodes)
    nfin = t.n.astype(np.int64)
    term = t.terminal
    logs = [t.log(j) for j in range(N)]
    times = [np.asarray(lg[0]) for lg in logs]
    vals = [np.asarray(lg[1], dtype=np.float64) for lg in logs]
    born = np.array([tm[0] if len(tm) else 0 for tm in times])
    own = np.array([v[0] if len(v) else np.nan for v in vals])
    kids = [list(t.kids(j)) if callable(t.kids) else list(t.kids[j]) for j in range(N)]
    depth = np.zeros(N, dtype=np.int64)
    order = [0]
    for j in order:
        for c in kids[j]:
            depth[c] = depth[j] + 1
            order.append(c)

    def values(j, Tm):
        """Every rule's value of node j as of time Tm (post-order over its subtree)."""
        out = {}
        stack = [(j, False)]
        while stack:
            x, done = stack.pop()
            if not done:
                stack.append((x, True))
                for c in kids[x]:
                    if born[c] <= Tm:
                        stack.append((c, False))
                continue
            nx = int(np.searchsorted(times[x], Tm, "right"))
            ks = [c for c in kids[x] if born[c] <= Tm and c in out]
            r = {}
            if not np.isnan(term[x]):
                v = float(term[x])
                r = {k: v for k in RULES}
                r["_sd"] = {k: 0.0 for k in RULES}
                r["_F"] = {key: (GRID >= v).astype(float) for key in BS}
                r["_eff"] = {f"pib:{c:g}": float(max(nx, 1)) for c in PIB}
                out[x] = (r, nx)
                continue
            r["mean"] = float(vals[x][:nx].mean()) if nx else own[x]
            if not ks:
                for k in RULES:
                    if k != "mean":
                        r[k] = own[x]
                r["_sd"] = {f"clark:{a}:{rr}": a / math.sqrt(max(nx, 1)) for a, rr in CLARK}
                r["_F"] = {key: bs_leaf(own[x], key[0]) for key in BS}
                r["_eff"] = {f"pib:{c:g}": 1.0 for c in PIB}
                out[x] = (r, nx)
                continue
            r["_eff"] = {}
            for cp in PIB:
                key = f"pib:{cp:g}"
                qa = np.array([1 - out[c][0][key] for c in ks])
                N_ = max(nx, 1)
                lam = cp * math.sqrt(N_) / (len(ks) + N_)
                pb = pibar(qa, np.full(len(ks), 1.0 / len(ks)), lam)
                w = np.array([min(1.0, N_ * pb[i]) if out[c][1] <= 1 and np.isnan(term[c]) else out[c][0]["_eff"][key] for i, c in enumerate(ks)])
                r[key] = float((own[x] + (w * qa).sum()) / (1.0 + w.sum()))
                r["_eff"][key] = float(1.0 + w.sum())
            r["max1"] = max(1 - out[c][0]["max1"] for c in ks)
            k16 = [c for c in ks if out[c][1] >= 16]
            r["max16"] = max(1 - out[c][0]["max16"] for c in k16) if k16 else own[x]
            for v in MINV:
                kv = [c for c in ks if out[c][1] >= v]
                r[f"max{v}"] = max(1 - out[c][0][f"max{v}"] for c in kv) if kv else own[x]
            for mm, b, kk in SHMAX:
                key = f"shmax:{mm:g}:{b:g}:{kk:g}"
                est = [1 - out[c][0][key] for c in ks if out[c][1] >= mm]
                pr = max(est) if est else own[x]
                n0 = b + kk * math.log(1 + len(ks))
                r[key] = max((out[c][1] * (1 - out[c][0][key]) + n0 * pr) / (out[c][1] + n0) for c in ks)
            for b, kk in SHRK:
                key = f"shrk:{b:g}:{kk:g}"
                n0 = b + kk * math.log(1 + len(ks))
                r[key] = max((out[c][1] * (1 - out[c][0][key]) + n0 * own[x]) / (out[c][1] + n0) for c in ks)
            for a, bb in SHRD:
                key = f"shrd:{a:g}:{bb:g}"
                n0 = a if depth[x] == 0 else bb
                r[key] = max((out[c][1] * (1 - out[c][0][key]) + n0 * own[x]) / (out[c][1] + n0) for c in ks)
            # Shrinkage: each child's value pulled toward a prior with n0 pseudo-visits before the max --
            # the node's own net value (shrown), or the visit-weighted mean of its children (shrmean).
            for n0 in SHRINK:
                for tag in ("shrown", "shrmean"):
                    key = f"{tag}:{n0}"
                    cv = [(1 - out[c][0][key], out[c][1]) for c in ks]
                    if tag == "shrown":
                        pr = own[x]
                    else:
                        tot = sum(nc for _, nc in cv)
                        pr = sum(v * nc for v, nc in cv) / max(tot, 1)
                    r[key] = max((nc * v + n0 * pr) / (nc + n0) for v, nc in cv)
            sdd = {}
            for a, rr in CLARK:
                key = f"clark:{a}:{rr}"
                items = []
                for c in ks:
                    rc, nc = out[c]
                    sc = max(rc["_sd"][key], a / math.sqrt(max(nc, 1)))
                    items.append((1 - rc[key], sc))
                r[key], sdd[key] = clark_max(items, rr)
            r["_sd"] = sdd
            r["_F"] = {}
            newest = sorted(ks, key=lambda c: born[c])
            pseudo = {}
            for key in BS:
                sd, mm_, rr_ = key
                # the child's value for us is 1 - its own: P(1 - v_c <= t) = 1 - P(v_c < 1 - t), GRID symmetric
                F = np.prod([1.0 - out[c][0]["_F"][key][::-1] for c in ks], axis=0)
                if mm_ > 0:
                    pk = (sd, rr_)
                    if pk not in pseudo:
                        # one proposal: a mixture over the last r proposals' net values (for us)
                        last = newest[-int(rr_):]
                        pseudo[pk] = np.mean([bs_leaf(1 - own[c], sd) if np.isnan(term[c]) else (GRID >= 1 - term[c]).astype(float) for c in last], axis=0)
                    F = F * pseudo[pk] ** mm_  # the pseudo-node: the best of the next m proposals
                r["_F"][key] = F
                r[f"bsmed:{sd:g}:{mm_:g}:{rr_:g}"], r[f"bsmean:{sd:g}:{mm_:g}:{rr_:g}"] = bs_stats(F)
            out[x] = (r, nx)
        values.last = out
        return out[j][0], len([c for c in kids[j] if born[c] <= Tm])

    # Evaluation nodes: the root, then the most visited non-terminal nodes at depths 1 and 2.
    ev = [0]
    for d in (1, 2):
        cand = [j for j in range(N) if depth[j] == d and nfin[j] >= BIG and np.isnan(term[j])]
        ev += sorted(cand, key=lambda j: -nfin[j])[:PER_DEPTH]
    # Pick regret at the root: each rule's best root child at s (by 1 - its value) vs the child that is best at the
    # end (shrink-to-own n0=1 at the full budget, robust for thin children); also the most visited child (PUCT's own
    # pick). The visits were spent by the saved search: this is the value read-out for the pick, not the dynamics.
    fin0, _ = values(0, 10**12)
    fall = values.last
    PREF = "shrown:1" if "shrown:1" in fin0 else "max1"
    deep = {c: 1 - fall[c][0][PREF] for c in kids[0] if c in fall}
    for s_ in S:
        if s_ * 4 > nfin[0]:
            continue
        values(0, times[0][s_ - 1])
        o = values.last
        ks0 = [c for c in kids[0] if c in o and o[c][1] >= 1 and c in deep]
        if len(ks0) < 2:
            continue
        bd = max(deep[c] for c in ks0)
        for rule in RULES:
            pk = max(ks0, key=lambda c: 1 - o[c][0][rule])
            picks[(rule, s_)].append(deep[pk] - bd)
        pk = max(ks0, key=lambda c: (o[c][1], 1 - o[c][0]["max1"]))
        picks[("(most visited)", s_)].append(deep[pk] - bd)
    for j in ev:
        fin, _ = values(j, 10**12)
        for s in S:
            if s * 4 > nfin[j]:
                continue
            Tm = times[j][s - 1]
            v, k = values(j, Tm)
            kb = "k<8" if k < 8 else ("k<32" if k < 32 else "k>=32")
            for rule in RULES:
                d = v[rule] - fin[rule]
                acc[(rule, s, min(int(depth[j]), 2), kb)].append(d)
                rows[(rule, s)].append([v[rule], own[j]] + [fin[r] for r in REFS] + [min(int(depth[j]), 2), k])
    print(f"{os.path.basename(p)} done", file=sys.stderr, flush=True)

print(f"{len(files)} trees from {T}; drift = value at s visits - value at the end (same rule); bias +- se, rmse")
for dsel in (0, 1, 2, None):
    print(f"\n== depth {dsel if dsel is not None else 'all'} ==")
    print("rule".ljust(16) + "".join(f"s={s}".rjust(26) for s in S))
    for rule in RULES:
        row = rule.ljust(16)
        for s in S:
            d = np.array([x for (rr, ss, dd, kb), xs in acc.items() if rr == rule and ss == s and (dsel is None or dd == dsel) for x in xs])
            row += (f"{d.mean():+.3f}+-{d.std() / max(math.sqrt(len(d)), 1):.3f} {math.sqrt((d ** 2).mean()):.3f} (n{len(d)})" if len(d) >= 5 else "-").rjust(26)
        print(row)
print("\n== by children at s (all depths) ==")
for kb in ("k<8", "k<32", "k>=32"):
    for rule in RULES:
        d = np.array([x for (rr, ss, dd, kk), xs in acc.items() if rr == rule and kk == kb for x in xs])
        if len(d) >= 5:
            print(f"{kb:6s} {rule:16s} bias {d.mean():+.3f} +- {d.std() / math.sqrt(len(d)):.3f}  rmse {math.sqrt((d ** 2).mean()):.3f}  (n {len(d)})")

print("\n== against common deep references (value at the end under a fixed rule) ==")
print("adj = value - the node's own net value; corr(adj at s, ref adj at the end) = how much of the deep search's")
print("correction the rule already shows at s (a constant estimator has drift 0 and corr 0)")
for s_ in S:
    print(f"-- s={s_}")
    for rule in RULES:
        a = np.array(rows[(rule, s_)])
        if len(a) < 5:
            continue
        line = f"   {rule:16s}"
        for i, r in enumerate(REFS):
            ref = a[:, 2 + i]
            e = a[:, 0] - ref
            adj, radj = a[:, 0] - a[:, 1], ref - a[:, 1]
            c = np.corrcoef(adj, radj)[0, 1] if adj.std() > 1e-9 else 0.0
            line += f"  vs {r}: bias {e.mean():+.3f} rmse {np.sqrt((e ** 2).mean()):.3f} corr {c:+.2f}"
        print(line)

print("\n== vs the max16 reference by depth and by children at s (all s pooled) ==")
for rule in RULES:
    a = np.array([x for (rr, ss), xs in rows.items() if rr == rule for x in xs])
    if len(a) < 5:
        continue
    e = a[:, 0] - a[:, 3]
    parts = []
    for name, msk in (("d0", a[:, -2] == 0), ("d1", a[:, -2] == 1), ("k<16", a[:, -1] < 16), ("k16-63", (a[:, -1] >= 16) & (a[:, -1] < 64)), ("k>=64", a[:, -1] >= 64)):
        if msk.sum() >= 5:
            parts.append(f"{name} {e[msk].mean():+.3f}+-{e[msk].std() / np.sqrt(msk.sum()):.3f} (n{msk.sum()})")
    print(f"   {rule:16s} " + "  ".join(parts))

print("\n== pick regret at the root: deep value (shrown:1 at the end) of each rule's best child at s minus the best child's ==")
print("rule".ljust(16) + "".join(f"s={s_}".rjust(18) for s_ in S))
for rule in ["(most visited)"] + RULES:
    row = rule.ljust(16)
    for s_ in S:
        d = np.array(picks.get((rule, s_), []))
        row += (f"{d.mean():+.4f}+-{d.std() / max(math.sqrt(len(d)), 1):.4f}" if len(d) >= 5 else "-").rjust(18)
    print(row)

