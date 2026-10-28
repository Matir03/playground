"""Tier-2 Q for widening (2026-10-27, user): PUCT ranks a lattice kid by the max of what is below it, but a widening
cares about the value of the NEXT turn found below it. On saved deep trees' root lattices: for every expanded lattice
node's kid with >= MINT turns below it (root children, discovery order), each predictor of the next turn's value from
the turns found so far: max, mean, EWMA (alpha), last. Truth: the next turn's initial (static) value and its final
searched value (shrink-to-own n0=1 max at the tree's budget), root mover's side, in logits. Reports logit MSE, corr,
and concordance between sibling kids (at the same discovery time: whose next turn is better). Env: TREES, NTREES, MINT.
"""
import glob, os, sys, collections
import numpy as np

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
MINT = int(os.environ.get("MINT", 4))
PER = 10
ALPHAS = [0.1, 0.25, 0.5]


def logit(v):
    v = np.clip(v, 1e-4, 1 - 1e-4)
    return np.log(v / (1 - v))


def pairs(mask, packed):
    out = {}
    m = int(mask)
    for v in range(64):
        if m >> v & 1:
            out[v] = (int(packed[v // PER]) >> (6 * (v % PER))) & 63
    return out


preds = ["max", "mean"] + [f"ewma{a}" for a in ALPHAS] + ["last"]
err = {t: collections.defaultdict(list) for t in ("static", "searched")}
conc = {t: collections.defaultdict(lambda: [0.0, 0]) for t in ("static", "searched")}
rng = np.random.default_rng(0)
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
    born = np.array([lg[0][0] if len(lg[0]) else 0 for lg in logs])
    v = own.copy()
    for j in range(N - 1, -1, -1):
        if not np.isnan(t.terminal[j]):
            v[j] = t.terminal[j]
        elif t.kids[j]:
            v[j] = max((n[c] * (1 - v[c]) + own[j]) / (n[c] + 1) for c in t.kids[j])
    ks = sorted([c for c in t.kids[0] if np.isnan(t.terminal[c])], key=lambda c: born[c])
    if len(ks) < 16:
        continue
    sink = t.nodes["sink"]
    tp = [pairs(lat.nodes["mask"][sink[c]], lat.nodes["packed"][sink[c]]) for c in ks]
    vals = {"static": logit(np.array([1 - own[c] for c in ks])), "searched": logit(np.array([1 - v[c] for c in ks]))}
    by = collections.defaultdict(list)
    for i, d in enumerate(tp):
        for a, b in d.items():
            by[(a, b)].append(i)
    for x in range(len(lat.nodes)):
        nd = lat.nodes[x]
        if nd["kind"] != 0 or not nd["expanded"]:
            continue
        xp = pairs(nd["mask"], nd["packed"])
        if xp:
            it = iter(xp.items())
            cand = set(by.get(next(it), []))
            for ab in it:
                cand &= set(by.get(ab, []))
        else:
            cand = set(range(len(ks)))
        kidseq = []
        for k in lat.kids(x):
            if k["dead"]:
                continue
            seq = sorted(i for i in cand if tp[i].get(int(k["var"])) == int(k["choice"]))
            if len(seq) >= MINT:
                kidseq.append(seq)
        for tname, val in vals.items():
            # per kid: predictions of each next turn from the ones before
            at = []  # (time index i, kid j, {pred: value}, truth)
            for j, seq in enumerate(kidseq):
                e = {a: None for a in ALPHAS}
                for s in range(1, len(seq)):
                    prev = val[seq[:s]]
                    for a in ALPHAS:
                        e[a] = prev[-1] if e[a] is None else (1 - a) * e[a] + a * prev[-1]
                    p = {"max": prev.max(), "mean": prev.mean(), "last": prev[-1], **{f"ewma{a}": e[a] for a in ALPHAS}}
                    y = val[seq[s]]
                    for k2, pv in p.items():
                        err[tname][k2].append((pv, y))
                    at.append((seq[s], j, p, y))
            # sibling concordance: pairs of predictions from different kids, nearby discovery times
            if len(kidseq) >= 2 and len(at) >= 2:
                m = min(400, len(at) * 4)
                ii, jj = rng.integers(0, len(at), m), rng.integers(0, len(at), m)
                for a1, b1 in zip(ii, jj):
                    A, B = at[a1], at[b1]
                    if A[1] == B[1] or abs(A[0] - B[0]) > 50 or A[3] == B[3]:
                        continue
                    for k2 in preds:
                        c = conc[tname][k2]
                        d = (A[2][k2] - B[2][k2]) * (A[3] - B[3])
                        c[0] += 1.0 if d > 0 else (0.5 if A[2][k2] == B[2][k2] else 0.0)
                        c[1] += 1
print(f"{len(files)} trees; lattice kids with >= {MINT} turns below; predict the next turn's value (logits) from the earlier ones")
for tname in ("static", "searched"):
    print(f"\ntruth = next turn's {tname} value")
    for k2 in preds:
        a = np.array(err[tname][k2])
        mse = np.mean((a[:, 0] - a[:, 1]) ** 2)
        bias = np.mean(a[:, 0] - a[:, 1])
        corr = np.corrcoef(a[:, 0], a[:, 1])[0, 1]
        c = conc[tname][k2]
        print(f"  {k2:9s} mse {mse:.3f}  bias {bias:+.3f}  corr {corr:.3f}  sibling concordance {c[0] / max(c[1], 1):.3f} ({c[1]} pairs, n {len(a)})")
