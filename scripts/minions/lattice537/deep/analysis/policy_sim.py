"""Tier-1 selection policies replayed on saved deep trees (2026-10-25 night: tune refutation-balance selection offline).

A saved 16k-visit tree is the oracle: a node's children are revealed in discovery order, one per widening, each with
its saved first (net) value; terminals keep their value. A policy runs BUDGET serial visits (max backup, the
creation of a node its first visit) and plays its most visited root child; the pick is scored by its deep value in the
full tree (shrink-to-own n0=1 max at 16k, root mover's side; also max16), relative to the best deep root child.
Where the saved tree has no more children for a node, it stops widening there; a node with nothing left to visit
(no saved children, or all its children frozen and none left to reveal) is frozen: a known value, never chosen
again, and the visit that found it restarts uncounted (a deterministic policy would otherwise repeat the dead path).

Policies:
  puct:c:pwc         PUCT (uniform prior, as vprior=100) with progressive widening k = ceil(pwc * n^0.5)
  bs:sd:m:wk[:g]     refutation-balance (tier1.rs bs_choose): leaf logit-normal sd, best-of-m pseudo-node in the
                     values passed up, widening arm = one proposal times wk; v* = median of the children's max;
                     each child's score divided by its visits^g (a deep child needs more visits to move; g = 0: none)
Env: TREES, BUDGET (800), POLICIES (comma list), NTREES.
"""
import glob, os, sys
import numpy as np
from math import erfc, sqrt

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
BUDGET = int(os.environ.get("BUDGET", 800))
PICK = int(os.environ.get("PICK", 0))  # > 0: play the best value among root children with >= PICK visits
POLICIES = os.environ.get("POLICIES", "puct:1.5:16,bs:0.15:64:1,bs:0.15:0:1,bs:0.3:64:1,bs:0.15:64:3,bs:0.15:64:0.3").split(",")

G = 49
X = np.linspace(-6, 6, G)
GV = 1 / (1 + np.exp(-X))


def logit(v):
    v = min(max(v, 1e-6), 1 - 1e-6)
    return np.log(v / (1 - v))


_erfc = np.vectorize(erfc)


def leaf(v, sd):
    f = 0.5 * _erfc(-(X - logit(v)) / (sd * sqrt(2)))
    f[-1] = 1.0
    return f


def step(v):
    f = (GV >= v - 1e-9).astype(float)
    f[-1] = 1.0
    return f


def for_parent(f):
    d = 1.0 - f[::-1]
    d[-1] = 1.0
    return d


def cdf_at(f, v):
    p = np.clip((logit(v) + 6) / 12 * (G - 1), 0, G - 1)
    i = min(int(p), G - 2)
    a = p - i
    return f[i] * (1 - a) + f[i + 1] * a


def quantile(f, q):
    i = int(np.argmax(f >= q))
    if i == 0:
        return GV[0]
    lo, hi = f[i - 1], f[i]
    a = (q - lo) / (hi - lo) if hi > lo else 0.5
    x = X[i - 1] + a * (X[i] - X[i - 1])
    return 1 / (1 + np.exp(-x))


class Sim:
    def __init__(self, kids, own, term, pol):
        self.kids, self.own, self.term = kids, own, term
        self.p = pol.split(":")
        self.kind = self.p[0]
        self.r = {}  # node -> children revealed
        self.n = {}  # node -> visits
        self.q = {}  # node -> value for its mover (max backup)
        self.cache = {}
        self.exhausted = 0
        self.frozen = set()

    def create(self, j):
        self.r[j] = 0
        self.n[j] = 0
        self.q[j] = float(self.term[j]) if not np.isnan(self.term[j]) else float(self.own[j])

    def value(self, j):
        if not np.isnan(self.term[j]):
            return float(self.term[j])
        if self.r[j] == 0:
            return float(self.own[j])
        return max(1 - self.q[c] for c in self.kids[j][: self.r[j]])

    def can_widen(self, j):
        return self.r[j] < len(self.kids[j])

    def dist(self, j):
        key = (self.n[j], self.r[j])
        hit = self.cache.get(j)
        if hit and hit[0] == key:
            return hit[1]
        sd, m = float(self.p[1]), float(self.p[2])
        if not np.isnan(self.term[j]):
            f = step(self.term[j])
        elif j in self.frozen or not self.kids[j]:
            # nothing more in the data below it: a known value, not an uncertain one
            f = step(self.q[j])
        elif self.r[j] == 0:
            f = leaf(self.own[j], sd)
        else:
            ks = self.kids[j][: self.r[j]]
            f = self.pseudo(j, m) if m > 0 and self.can_widen(j) else np.ones(G)
            for c in ks:
                f = f * for_parent(self.dist(c))
            f[-1] = 1.0
        self.cache[j] = (key, f)
        return f

    def pseudo(self, j, m):
        sd = float(self.p[1])
        ks = self.kids[j][: self.r[j]]
        last = ks[-8:]
        f = np.mean([leaf(1 - self.own[c], sd) if np.isnan(self.term[c]) else for_parent(step(self.term[c])) for c in last], axis=0)
        return f ** m

    def choose(self, j):
        """'widen' or a child."""
        r = self.r[j]
        if self.kind == "puct":
            c_puct, pwc = float(self.p[1]), float(self.p[2])
            if self.can_widen(j) and r < np.ceil(pwc * max(self.n[j], 1) ** 0.5):
                return "widen"
            if r == 0:
                return None
            ks = [c for c in self.kids[j][:r] if c not in self.frozen]
            if not ks:
                return None
            sq = sqrt(max(self.n[j], 1))
            u = [(1 - self.q[c]) + c_puct * (1 / r) * sq / (1 + self.n[c]) for c in ks]
            return ks[int(np.argmax(u))]
        # bs
        if self.can_widen(j) and r < 2:
            return "widen"
        if r == 0:
            return None
        wk = float(self.p[3])
        ks = self.kids[j][:r]
        ds = [for_parent(self.dist(c)) for c in ks]
        own = np.prod(ds, axis=0)
        own[-1] = 1.0
        vstar = quantile(own, 0.5)
        best = max(range(r), key=lambda i: 1 - self.q[ks[i]])
        g = float(self.p[4]) if len(self.p) > 4 else 0.0
        sc = [(cdf_at(d, vstar) if i == best else 1 - cdf_at(d, vstar)) / max(self.n[ks[i]], 1) ** g
              if (self.kids[ks[i]] and ks[i] not in self.frozen) else -1.0 for i, d in enumerate(ds)]
        pick = int(np.argmax(sc))
        if sc[pick] < 0 and not self.can_widen(j):
            return None
        if self.can_widen(j):
            ps = self.pseudo(j, 1.0)
            if wk * (1 - cdf_at(ps, vstar)) > sc[pick]:
                return "widen"
        return ks[pick]

    def visit(self):
        path = [0]
        j = 0
        while True:
            if not np.isnan(self.term[j]):
                v = float(self.term[j])
                break
            ch = self.choose(j)
            if ch == "widen":
                c = self.kids[j][self.r[j]]
                self.r[j] += 1
                self.create(c)
                path.append(c)
                v = self.q[c]
                break
            if ch is None:
                # nothing left below j in the data: freeze it and start over (uncounted)
                self.exhausted += 1
                self.frozen.add(j)
                self.cache.pop(j, None)
                for x in path:
                    self.cache.pop(x, None)
                return j != 0
            path.append(ch)
            j = ch
        # backup: counts, then max values bottom-up along the path
        for x in path:
            self.n[x] += 1
        for x in reversed(path):
            self.q[x] = self.value(x)
        return True

    def run(self, budget):
        self.create(0)
        self.n[0] = 1
        while self.n[0] < budget:
            if not self.visit():
                break
        rk = self.kids[0][: self.r[0]]
        if PICK > 0:
            # the best value among children with >= PICK visits
            el = [c for c in rk if self.n[c] >= PICK] or rk
            return max(el, key=lambda c: 1 - self.q[c])
        return max(rk, key=lambda c: (self.n[c], 1 - self.q[c]))


res = {p: [] for p in POLICIES}
exh = {p: [] for p in POLICIES}
for path in files:
    t = mt.load(path)
    N = int(t.n_nodes)
    n = t.n.astype(np.int64)
    logs = [t.log(j) for j in range(N)]
    born = np.array([lg[0][0] if len(lg[0]) else 0 for lg in logs])
    own = np.array([lg[1][0] if len(lg[1]) else np.nan for lg in logs], dtype=float)
    term = np.array(t.terminal, dtype=float)
    kids = [sorted(t.kids[j], key=lambda c: born[c]) for j in range(N)]
    # deep values: shrink-to-own n0=1 max and max16, node mover's side
    v1 = own.copy()
    v16 = own.copy()
    for j in range(N - 1, -1, -1):
        if not np.isnan(term[j]):
            v1[j] = v16[j] = term[j]
        elif kids[j]:
            v1[j] = max((n[c] * (1 - v1[c]) + own[j]) / (n[c] + 1) for c in kids[j])
            k16 = [c for c in kids[j] if n[c] >= 16]
            if k16:
                v16[j] = max(1 - v16[c] for c in k16)
    best1 = max(1 - v1[c] for c in kids[0])
    best16 = max((1 - v16[c] for c in kids[0] if n[c] >= 16), default=np.nan)
    for p in POLICIES:
        s = Sim(kids, own, term, p)
        c = s.run(BUDGET)
        res[p].append((1 - v1[c] - best1, 1 - v16[c] - best16 if n[c] >= 16 else np.nan, s.r[0], s.n[c]))
        exh[p].append(s.exhausted / BUDGET)
    print(f"{os.path.basename(path)}: " + "  ".join(f"{p} {res[p][-1][0]:+.3f}" for p in POLICIES), file=sys.stderr, flush=True)

base = np.array([r[0] for r in res[POLICIES[0]]])
print(f"{len(base)} trees, budget {BUDGET}. Pick's deep value minus the best root child's (shrink n0=1 at 16k; max16 where the pick has >= 16 visits)")
for p in POLICIES:
    a = np.array(res[p], dtype=float)
    d = a[:, 0] - base
    print(f"  {p:18s} regret {a[:, 0].mean():+.4f}  max16 {np.nanmean(a[:, 1]):+.4f}  vs {POLICIES[0]} {d.mean():+.4f} +- {d.std(ddof=1) / np.sqrt(len(d)):.4f}"
          f"  root children {a[:, 2].mean():.0f}  pick visits {a[:, 3].mean():.0f}  data-limited visits {np.mean(exh[p]):.1%}")
