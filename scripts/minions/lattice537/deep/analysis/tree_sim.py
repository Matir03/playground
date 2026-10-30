"""Simulated tier-1 search inside saved deep trees (2026-10-30, user: "can't we do a full simulated search within these
large trees?"). Each saved node holds its own net value (its first log entry, for its mover) and its children in birth
order, so a serial search can be replayed offline with any selection rule: widening as production (a node with fewer
than ceil(16 n^0.5) children widens, taking its next saved child in birth order, whose value is the visit's leaf
value), max backup (a node's value is its best child's for its mover once it has children; production bp=inf), and
the rule's selection otherwise. A node wanting a child the saved tree never found is off-tree: it stops widening and
selects among what it has (reported). Root pick = most visited child (ties by value), scored by its deep value (the
saved tree's final shrink-to-own n0=1 max backup) minus the best deep value over ALL the saved root children.

Rules: puct (c 1.5, uniform priors ~ production's vprior=100), puct c3, round robin (fewest visits, ties by value),
frac (the user's fractional PUCT: when PUCT picks a thin child -- one visit, no children -- it gets the fraction of a
visit that brings its score down to the runner-up's and the selection is redone; a real visit only once its
accumulated fraction reaches 1), pibar (Grill et al.: select argmax pi-bar_a - n_a/(N+1), pi-bar from the children's
values with lambda_N = c sqrt(N)/(K+N), uniform prior), rhomix (track y ~ prior^(1-a) rho^a, rho = P(child is best)
under N(value, s0/sqrt(n)) posteriors, a = 1 - lambda_N: the KL interpolation between the prior and balance).
Validation: the puct rule's root visit counts at 800 vs the saved search's own at 800 (it ran 256 in flight, so not
exact). Env: TREES, NTREES, BUDGETS (200,400,800,1600), RULES."""
import glob, math, os, sys
import numpy as np

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/run32k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
BUD = [int(x) for x in os.environ.get("BUDGETS", "200,400,800,1600").split(",")]
RULES = os.environ.get("RULES", "puct,puct3,rr,frac,pibar,rhomix").split(",")
PWC, PWA, S0 = 16.0, 0.5, 0.1
rng = np.random.default_rng(0)


def pibar(q, lam):
    k = len(q)
    prior = np.full(k, 1.0 / k)
    lo, hi = float(np.max(q + lam * prior)), float(np.max(q)) + lam
    for _ in range(40):
        a = 0.5 * (lo + hi)
        if (lam * prior / np.maximum(a - q, 1e-12)).sum() > 1:
            lo = a
        else:
            hi = a
    p = lam * prior / np.maximum(0.5 * (lo + hi) - q, 1e-12)
    return p / p.sum()


class Sim:
    def __init__(s, t, own, term, kids, rule):
        s.own, s.term, s.kids, s.rule = own, term, kids, rule
        N = len(own)
        s.n = np.zeros(N)
        s.wsum = np.zeros(N)  # sum of leaf values (for the mean of a childless node)
        s.q = np.zeros(N)  # value for the node's mover
        s.ch = [[] for _ in range(N)]  # sim children (saved ids) in birth order
        s.frac = np.zeros(N)
        s.off = 0
        s.n[0] = 1
        s.wsum[0] = own[0]
        s.q[0] = own[0]

    def wants_widen(s, x):
        k = math.ceil(PWC * max(s.n[x], 1) ** PWA)
        return len(s.ch[x]) < k

    def scores(s, x, c=1.5):
        cs = s.ch[x]
        n = s.n[cs] + s.frac[cs]
        v = 1 - s.q[cs]
        return v + c * (1.0 / len(cs)) * math.sqrt(max(s.n[x], 1)) / (1 + n), v, n

    def select(s, x):
        cs = s.ch[x]
        r = s.rule
        if r in ("puct", "puct3"):
            u, _, _ = s.scores(x, 1.5 if r == "puct" else 3.0)
            return cs[int(np.argmax(u))]
        if r == "rr":
            v = 1 - s.q[cs]
            return cs[int(np.argmax(-s.n[cs] * 1e3 + v))]
        if r == "frac":
            for _ in range(10000):
                u, v, n = s.scores(x)
                i = int(np.argmax(u))
                a = cs[i]
                if s.n[a] > 1 or s.ch[a] or len(cs) == 1:
                    return a
                u2 = np.partition(u, -2)[-2]
                pe = 1.5 * (1.0 / len(cs)) * math.sqrt(max(s.n[x], 1))
                gap = u2 - v[i]
                need = (pe / gap - 1) - n[i] if gap > 0 else 1e9
                w = max(need, 1e-6)
                if s.frac[a] + w < 1:
                    s.frac[a] += w
                    continue
                s.frac[a] = 0
                return a
            return a
        K = len(cs)
        N = max(s.n[x], 1)
        lam = 1.5 * math.sqrt(N) / (K + N)
        v = 1 - s.q[cs]
        if r == "pibar":
            y = pibar(v, lam)
        else:  # rhomix
            sd = S0 / np.sqrt(np.maximum(s.n[cs], 1))
            draws = v[None, :] + sd[None, :] * rng.standard_normal((256, K))
            rho = np.bincount(draws.argmax(1), minlength=K) / 256.0
            a = max(0.0, 1.0 - lam)
            y = (1.0 / K) ** (1 - a) * np.maximum(rho, 1e-4) ** a
            y = y / y.sum()
        return cs[int(np.argmax(y - s.n[cs] / (N + 1)))]

    def visit(s):
        path = [0]
        x = 0
        while True:
            if not np.isnan(s.term[x]):
                leaf = float(s.term[x])
                break
            saved = s.kids[x]
            if s.wants_widen(x) and len(s.ch[x]) < len(saved):
                c = saved[len(s.ch[x])]
                s.ch[x].append(c)
                path.append(c)
                leaf = float(s.term[c]) if not np.isnan(s.term[c]) else float(s.own[c])
                x = c
                break
            if s.wants_widen(x) and s.ch[x] is not None and len(saved) <= len(s.ch[x]) and s.n[x] < 1e9:
                s.off += 1
            if not s.ch[x]:
                leaf = float(s.own[x])  # a childless node that cannot widen: its own value again
                break
            x = s.select(x)
            path.append(x)
        # backup: leaf is for x's mover
        v = leaf
        for y in reversed(path):
            s.n[y] += 1
            s.wsum[y] += v
            if s.ch[y]:
                s.q[y] = max(1 - s.q[c] for c in s.ch[y])
            else:
                s.q[y] = s.wsum[y] / s.n[y]
            v = 1 - v


def deep_values(own, term, kids, nfin):
    N = len(own)
    d = np.array(own, dtype=float)
    order = [0]
    for j in order:
        order.extend(kids[j])
    for x in reversed(order):
        if not np.isnan(term[x]):
            d[x] = term[x]
            continue
        ks = kids[x]
        if ks:
            d[x] = max((nfin[c] * (1 - d[c]) + own[x]) / (nfin[c] + 1) for c in ks)
    return d


res = {r: {b: [] for b in BUD} for r in RULES}
offs = {r: [] for r in RULES}
val = []
for p in files:
    t = mt.load(p)
    N = int(t.n_nodes)
    logs = [t.log(j) for j in range(N)]
    own = np.array([lg[1][0] if len(lg[1]) else np.nan for lg in logs], dtype=float)
    term = np.asarray(t.terminal, dtype=float)
    kids = [list(t.kids(j)) if callable(t.kids) else list(t.kids[j]) for j in range(N)]
    nfin = np.array([len(lg[1]) for lg in logs])
    if not kids[0] or np.isnan(own[0]):
        continue
    own = np.where(np.isnan(own), 0.5, own)
    deep = deep_values(own, term, kids, nfin)
    rv = {c: 1 - deep[c] for c in kids[0]}
    best = max(rv.values())
    for r in RULES:
        s = Sim(t, own, term, kids, r)
        done = 1
        for b in BUD:
            while done < b:
                s.visit()
                done += 1
            cs = s.ch[0]
            pk = max(cs, key=lambda c: (s.n[c], 1 - s.q[c]))
            res[r][b].append(best - rv[pk])
            if r == "puct" and b == 800:
                # the saved search's own root visit counts at its visit 800
                g800 = 800
                saved_n = np.array([np.sum(np.asarray(logs[c][0]) <= g800) for c in kids[0]])
                sim_n = np.array([s.n[c] if c in set(cs) else 0 for c in kids[0]])
                m = (saved_n > 0) | (sim_n > 0)
                spick = kids[0][int(np.argmax(saved_n))]
                val.append((np.corrcoef(saved_n[m], sim_n[m])[0, 1] if m.sum() > 2 else np.nan, float(spick == pk), best - rv[spick]))
        offs[r].append(s.off / max(BUD))
    print(f"{os.path.basename(p)} done", file=sys.stderr, flush=True)

n = len(res[RULES[0]][BUD[0]])
print(f"{n} trees from {T}; root pick regret (deep value of the best saved root child - the pick's), +- SE; lower is better")
print(f"{'rule':10s}" + "".join(f"B={b}".rjust(18) for b in BUD) + "   off-tree / visit")
for r in RULES:
    print(f"{r:10s}" + "".join(f"{np.mean(res[r][b]):.4f}+-{np.std(res[r][b]) / math.sqrt(len(res[r][b])):.4f}".rjust(18) for b in BUD) + f"   {np.mean(offs[r]):.4f}")
if val:
    v = np.array(val)
    print(f"\nvalidation (puct at 800 vs the saved search at its visit 800): corr of root visit counts {np.nanmean(v[:, 0]):.3f}, "
          f"same pick {v[:, 1].mean():.3f}; the saved search's own regret at 800 {v[:, 2].mean():.4f}")
for r in RULES:
    if r != "puct":
        for b in BUD:
            d = np.array(res[r][b]) - np.array(res["puct"][b])
            print(f"   {r:8s} - puct at B={b}: {d.mean():+.4f} +- {d.std() / math.sqrt(len(d)):.4f}")
