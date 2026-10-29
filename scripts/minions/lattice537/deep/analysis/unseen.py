"""Best unseen descent below a lattice node (2026-10-28, user). On saved 32k-visit deep trees (root lattice + the ~2-3k turns
found, each with its 1-visit static value and birth index): for each expanded root-lattice node X with >= MINM turns
below it, the static values (root mover's side, x = logit) of its turns in birth order -- found through ANY lattice
path. Then:
  A  distribution shape per node (sd, skew of x) and a 2-scalar normal's top end (fit to all / to the top half)
  B  birth order: are later-born turns worse? (standardized x vs birth rank within the node)
  C  replay: at prefix t (t turns below X seen), k = how many of the node's eventual top values are all already seen;
     P(k >= 1, 2, 5) by t; the gap best unseen - best seen
  D  predicting the best unseen value (and the next-born one) from the seen values: max seen, EWMA(0.25) of births,
     the order-statistic model (normal fit to the seen top half, best unseen = the next order statistic below what is
     seen, summed over k), and a pooled regression on (max, 2nd, 3rd seen, mean, sd, log t) -- residual sd in logit
Caveat: "eventual" = found by the 32k search, not every legal turn; bigger nodes are more truncated (reported by size).
Env: TREES, NTREES, MINM (20)."""
import glob, os, sys, collections
import numpy as np
from scipy import stats

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as mt

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/run32k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p][: int(os.environ.get("NTREES", 999))]
MINM = int(os.environ.get("MINM", 20))
PER = 10
PREF = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def logit(v):
    v = np.clip(np.asarray(v, float), 1e-3, 1 - 1e-3)
    return np.log(v / (1 - v))


def field_mask(m):
    """Per packed word, the 6-bit fields of the variables in mask m."""
    out = np.zeros(7, np.uint64)
    for v in range(64):
        if m >> v & 1:
            out[v // PER] |= np.uint64(63 << (6 * (v % PER)))
    return out


nodes = []  # per node: (x in birth order, tree id, commitments, eventual count)
roots_x = []
for ti, path in enumerate(files):
    lp = path.replace(".bin.zst", ".lat.bin.zst")
    if not os.path.exists(lp):
        continue
    t = mt.load(path)
    L = mt.load_lattices(lp)
    if 0 not in L:
        continue
    lat = L[0]
    ks = np.array(list(t.kids[0]))
    if len(ks) < MINM:
        continue
    found = t.nodes["found"][ks]
    ks = ks[np.argsort(found)]
    own = np.array([t.log(c)[1][0] if len(t.log(c)[1]) else np.nan for c in ks])
    term = t.terminal[ks]
    v = np.where(np.isnan(term), 1 - own, 1 - term)
    keep = ~np.isnan(v)
    ks, v = ks[keep], v[keep]
    x = logit(v)
    roots_x.append(x)
    sink = t.nodes["sink"][ks]
    tm = lat.nodes["mask"][sink].astype(np.uint64)
    tpk = lat.nodes["packed"][sink].astype(np.uint64)  # [T, 7]
    for j in range(len(lat.nodes)):
        nd = lat.nodes[j]
        if nd["kind"] != 0 or not nd["expanded"]:
            continue
        xm = int(nd["mask"])
        fm = field_mask(xm)
        sel = ((tm & np.uint64(xm)) == np.uint64(xm)) & np.all((tpk & fm) == (nd["packed"].astype(np.uint64) & fm), axis=1)
        if sel.sum() >= MINM:
            nodes.append((x[sel], ti, bin(xm).count("1")))
print(f"{len(roots_x)} trees, turns per root median {np.median([len(x) for x in roots_x]):.0f}; {len(nodes)} lattice nodes with >= {MINM} turns below "
      f"(median {np.median([len(n[0]) for n in nodes]):.0f}, root nodes included)")
if not nodes:
    sys.exit()

print("\nA. shape of x = logit(static) below a node")
for lab, sub in (("roots", [n for n in nodes if n[2] == 0]), ("inner", [n for n in nodes if n[2] > 0])):
    if not sub:
        continue
    sd = np.array([n[0].std() for n in sub])
    sk = np.array([stats.skew(n[0]) for n in sub])
    print(f"   {lab:5s} ({len(sub)}): sd median {np.median(sd):.2f} [{np.percentile(sd, 10):.2f}, {np.percentile(sd, 90):.2f}]  skew median {np.median(sk):+.2f}")
    e_all, e_top = collections.defaultdict(list), collections.defaultdict(list)
    for x, _, _ in sub:
        s, m = np.sort(x)[::-1], len(x)
        q = stats.norm.ppf((m - np.arange(1, m + 1) + 1 - 0.375) / (m + 0.25))
        h = max(m // 2, 3)
        b, a = np.polyfit(q[:h], s[:h], 1)
        for j in (1, 2, 5):
            e_all[j].append(x.mean() + x.std() * q[j - 1] - s[j - 1])
            e_top[j].append(a + b * q[j - 1] - s[j - 1])
    print("      normal top-j error (logit), fit to all: " + "  ".join(f"j={j} {np.mean(e):+.2f} (mae {np.mean(np.abs(e)):.2f})" for j, e in e_all.items()) +
          "   fit to top half: " + "  ".join(f"j={j} {np.mean(e):+.2f} (mae {np.mean(np.abs(e)):.2f})" for j, e in e_top.items()))

print("\nB. birth order within a node: standardized x by birth-rank decile")
dec = collections.defaultdict(list)
for x, _, _ in nodes:
    z = (x - x.mean()) / max(x.std(), 1e-6)
    r = np.arange(len(x)) / len(x)
    for d in range(10):
        dec[d].extend(z[(r >= d / 10) & (r < (d + 1) / 10)])
print("   " + " ".join(f"{np.mean(dec[d]):+.2f}" for d in range(10)))
best_rank = [np.argmax(x) / len(x) for x, _, _ in nodes]
print(f"   the node's best turn is born at share {np.median(best_rank):.2f} (median) of its births; in the first 10%: {np.mean(np.array(best_rank) < 0.1):.2f}")

print("\nC. replay: k = how many of the node's eventual top values are already seen after t births")
for t in PREF:
    ks, gaps, n = [], [], 0
    for x, _, _ in nodes:
        m = len(x)
        if t >= m:
            continue
        rank = np.argsort(np.argsort(-x))  # 0 = best
        seen_rank = np.sort(rank[:t])
        k = int(np.sum(seen_rank == np.arange(t))) if t else 0
        # top-k contiguous from the best
        k = next((i for i in range(t) if seen_rank[i] != i), t)
        ks.append(k)
        gaps.append(x[t:].max() - x[:t].max())
    if ks:
        ks = np.array(ks)
        print(f"   t={t:3d} ({len(ks)} nodes): P(k>=1) {np.mean(ks >= 1):.2f}  P(k>=2) {np.mean(ks >= 2):.2f}  P(k>=5) {np.mean(ks >= 5):.2f}  "
              f"best unseen - best seen: mean {np.mean(gaps):+.2f} sd {np.std(gaps):.2f}, unseen better {np.mean(np.array(gaps) > 0):.2f}")

print("\nD. predicting the best unseen (BU) and next-born (NB) logit value from the seen ones")
feat, ybu, ynb, base = [], [], [], collections.defaultdict(list)
for x, _, _ in nodes:
    m = len(x)
    for t in PREF:
        if t < 3 or t >= m:
            continue
        s = np.sort(x[:t])[::-1]
        ew = x[0]
        for v in x[1:t]:
            ew = 0.75 * ew + 0.25 * v
        bu, nb = x[t:].max(), x[t]
        # order-statistic model: normal fit to the seen top half by QQ against an assumed population of m (the
        # eventual count, an oracle the search would have to estimate), then E[best unseen] = sum over k of
        # P(top k seen) * the (k+1)-th order statistic, with P from the seen ranks' plausibility (equal weights over
        # k = 0..t, truncated where the (k+1)-th statistic exceeds the k-th seen value)
        q = stats.norm.ppf((m - np.arange(1, m + 1) + 1 - 0.375) / (m + 0.25))
        h = max(t // 2, 2)
        b, a = np.polyfit(q[:h], s[:h], 1) if h >= 2 else (x.std(), x.mean())
        os_ = a + b * q  # expected order statistics of the population
        cand = [os_[k] for k in range(min(t, m - 1) + 1) if k == 0 or os_[k] <= s[k - 1] + 1e-9]
        osm = float(np.mean(cand)) if cand else float(os_[t])
        base["max seen"].append((s[0], bu, nb))
        base["EWMA 0.25"].append((ew, bu, nb))
        base["order-stat model"].append((osm, bu, nb))
        feat.append([s[0], s[1], s[2], x[:t].mean(), x[:t].std(), np.log(t), np.log(m)])
        ybu.append(bu)
        ynb.append(nb)
for name, rows in base.items():
    r = np.array(rows)
    for col, lab in ((1, "BU"), (2, "NB")):
        c = np.polyfit(r[:, 0], r[:, col], 1)
        res = r[:, col] - np.polyval(c, r[:, 0])
        print(f"   {name:17s} -> {lab}: raw bias {np.mean(r[:, 0] - r[:, col]):+.2f}, calibrated resid sd {res.std():.3f} (corr {np.corrcoef(r[:, 0], r[:, col])[0, 1]:.3f})")
F = np.array(feat)
for y, lab in ((np.array(ybu), "BU"), (np.array(ynb), "NB")):
    A = np.c_[F, np.ones(len(F))]
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ w
    A2 = np.c_[F[:, :6], np.ones(len(F))]  # without the oracle eventual count
    w2, *_ = np.linalg.lstsq(A2, y, rcond=None)
    print(f"   regression on (max, 2nd, 3rd, mean, sd, log t [, log m]) -> {lab}: resid sd {(y - A2 @ w2).std():.3f} (with log m {res.std():.3f}); target sd {y.std():.3f}")
