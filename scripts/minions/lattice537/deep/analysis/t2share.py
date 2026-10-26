"""Information sharing between turns through their commitments (2026-10-25: can tier 1's searched values steer tier 2?)

Tier 2 proposes turns from lattice statistics that only ever see static net values (sink values, expansion values);
a turn's searched value (tier 1, after replies are searched) never flows back. On the saved max-backup trees, per
root: its turns (children) in creation order, each with its commitments (the root lattice's (variable, choice)
pairs), its static net value (from the root mover's side) and its final searched value (shrink-to-own n0=1 max at
16k, from the root mover's side). The search correction of a turn = searched - static.

A. Is the search correction shared through commitments? Ridge regression on one-hot commitments, fitted on the first
   K well-visited turns, predicts the corrections of the later ones; vs the nearest earlier turn's correction (most
   commitments in common) and vs nothing (correction 0 = the static value alone).
B. Do later proposals repeat refuted ones? For each later turn: its overlap with earlier refuted turns (correction <
   -REF) and with earlier confirmed ones (correction > -0.02), and its own correction by that overlap.
C. Where does the eventual best turn come from? Its commitment overlap with the best of the first K turns (by
   searched value), with the best of the first K by static value, and with an average early turn.
"""
import glob, os, sys, collections
import numpy as np

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as m

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p]
K = int(os.environ.get("K", 32))
MINV = int(os.environ.get("MINV", 4))
REF = float(os.environ.get("REF", 0.10))
LAM = float(os.environ.get("LAM", 1.0))
N0 = 1.0

A = collections.defaultdict(list)  # model -> (pred, actual) of later turns' corrections
Bc = collections.defaultdict(list)
D = collections.defaultdict(lambda: collections.defaultdict(list))  # anchor kind -> distance bin -> later turns' (searched - best early, beats?)
C = collections.defaultdict(list)
stats = collections.Counter()
for p in files:
    t = m.load(p)
    N = int(t.n_nodes)
    n = t.n.astype(np.int64)
    logs = [t.log(j) for j in range(N)]
    born = np.array([lg[0][0] if len(lg[0]) else 0 for lg in logs])
    own = np.array([lg[1][0] if len(lg[1]) else np.nan for lg in logs])
    v = own.copy()
    for j in range(N - 1, -1, -1):
        if not np.isnan(t.terminal[j]):
            v[j] = t.terminal[j]
        elif t.kids[j]:
            v[j] = max((n[c] * (1 - v[c]) + N0 * own[j]) / (n[c] + N0) for c in t.kids[j])
    ks = sorted(t.kids[0], key=lambda c: born[c])
    ks = [c for c in ks if n[c] >= MINV and np.isnan(t.terminal[c])]
    if len(ks) < K + 8:
        continue
    stats["roots"] += 1
    static = np.array([1 - own[c] for c in ks])  # the turn's net value, root mover's side
    searched = np.array([1 - v[c] for c in ks])
    corr = searched - static
    cm = [set((a, b) for a, b in t.commits(c) if a < 64) for c in ks]
    feats = sorted(set().union(*cm))
    fi = {f: i for i, f in enumerate(feats)}
    X = np.zeros((len(ks), len(feats)))
    for i, s in enumerate(cm):
        for f in s:
            X[i, fi[f]] = 1.0
    E, L = slice(0, K), slice(K, len(ks))
    # A: ridge on the early corrections (centered), predicting later ones
    Xe, ye = X[E], corr[E]
    mu = ye.mean()
    w = np.linalg.solve(Xe.T @ Xe + LAM * np.eye(len(feats)), Xe.T @ (ye - mu))
    pred = X[L] @ w + mu
    ov = (X[L] @ Xe.T) / np.maximum(X[L].sum(1, keepdims=True), 1)  # share of a later turn's commitments in each early turn
    nn = corr[E][ov.argmax(1)]
    # the commitment-specific part alone: ridge on root-centered corrections, scored against centered later ones
    for lam2 in (10.0, 100.0):
        w2 = np.linalg.solve(Xe.T @ Xe + lam2 * np.eye(len(feats)), Xe.T @ (ye - mu))
        for i, a in enumerate(corr[L]):
            A[f"ridge l{lam2:g}"].append((X[L][i] @ w2 + mu, a))
    for i, a in enumerate(corr[L]):
        A["ridge"].append((pred[i], a))
        A["nearest"].append((nn[i], a))
        A["early mean"].append((mu, a))
        A["zero"].append((0.0, a))
    # B: overlap with refuted / confirmed earlier turns
    ref = corr[E] < -REF
    conf = corr[E] > -0.02
    for i, a in enumerate(corr[L]):
        oref = ov[i][ref].max() if ref.any() else 0.0
        ocon = ov[i][conf].max() if conf.any() else 0.0
        Bc["near refuted" if oref >= 0.8 and oref > ocon else ("near confirmed" if ocon >= 0.8 and ocon >= oref else "neither")].append(a)
        stats["later"] += 1
    # D: is it better to propose near the incumbents? later turns by their distance (commitments decided differently)
    # to the nearest of the early top-4, ranked by searched or by static value; value relative to the best early turn
    be = searched[E].max()
    for kind, rank in (("searched", searched), ("static", static), ("random", np.random.default_rng(0).random(len(ks)))):
        top = np.argsort(-rank[E])[:4]
        for i in range(K, len(ks)):
            dd = min(len(cm[i] ^ cm[j]) // 2 for j in top)
            bn = 0 if dd <= 1 else 2 if dd <= 2 else 4 if dd <= 4 else 8 if dd <= 8 else 99
            D[kind][bn].append((searched[i] - be, searched[i] > be))
    # C: the eventual best turn vs the early ones
    b = int(np.argmax(searched))
    if b >= K:
        sb = cm[b]
        jac = lambda s: len(s & sb) / max(len(s | sb), 1)
        C["best early (searched)"].append(jac(cm[int(np.argmax(searched[E]))]))
        C["best early (static)"].append(jac(cm[int(np.argmax(static[E]))]))
        C["average early"].append(np.mean([jac(cm[i]) for i in range(K)]))
        C["best early 4 (searched), max"].append(max(jac(cm[i]) for i in np.argsort(-searched[E])[:4]))
        ham = lambda s: len(s ^ sb) // 2  # variables decided differently (same variables decided)
        C["commitments changed from nearest of early top-4 (searched)"].append(min(ham(cm[i]) for i in np.argsort(-searched[E])[:4]))
        C["commitments changed from nearest of early top-4 (static)"].append(min(ham(cm[i]) for i in np.argsort(-static[E])[:4]))
        C["commitments changed from nearest early turn (any)"].append(min(ham(cm[i]) for i in range(K)))
        C["commitments per turn"].append(len(sb))
        stats["best late"] += 1
    else:
        stats["best early"] += 1
print(f"{stats['roots']} roots (>= {K + 8} turns with >= {MINV} visits); K = {K}; {stats['later']} later turns")
print("\nA. predicting later turns' search corrections (searched - static); actual sd "
      f"{np.std([a for _, a in A['zero']]):.3f}, mean {np.mean([a for _, a in A['zero']]):+.3f}")
for k, xs in A.items():
    pr, ac = np.array(xs).T
    c = np.corrcoef(pr, ac)[0, 1] if pr.std() > 1e-9 else 0.0
    print(f"   {k:12s} rmse {np.sqrt(((pr - ac) ** 2).mean()):.4f}  corr {c:+.3f}")
print(f"\nB. later turns' correction by their overlap (>= 80% of commitments) with earlier refuted (< -{REF}) / confirmed turns")
for k in ("near refuted", "near confirmed", "neither"):
    a = np.array(Bc[k])
    if len(a):
        print(f"   {k:15s} {len(a) / stats['later']:5.1%} of later turns, correction mean {a.mean():+.3f}, refuted share {np.mean(a < -REF):.2f}")
print(f"\nC. eventual best found after the first {K}: {stats['best late']} roots (early: {stats['best early']}); Jaccard overlap of its commitments with")
for k, xs in C.items():
    print(f"   {k:30s} {np.mean(xs):.3f}")
print(f"\nD. later turns by distance to the nearest early top-4 turn (commitments changed): share, mean searched - best early, P(beats best early)")
for kind in D:
    print(f"   top-4 by {kind}:")
    for bn in sorted(D[kind]):
        a = np.array(D[kind][bn])
        lab = {0: "<=1", 2: "2", 4: "3-4", 8: "5-8", 99: ">8"}[bn]
        print(f"      {lab:4s} {len(a) / stats['later']:5.1%}  {a[:, 0].mean():+.3f}  {a[:, 1].mean():.3f}")
