"""Turn-value distributions from lattice-sweep (2026-10-28, user). Per root: every turn its 200-visit search found, in
discovery order k, each with its own fresh search read at checkpoints (root mover's side). V = the value at the last
checkpoint (the target); x = logit(V). Reports:
  A  per-root shape of x: sd, skewness, excess kurtosis; how well a 2-scalar normal fit (mean, sd of x) predicts the
     top-j order statistics (expected normal order statistics of m draws), in value units
  B  discovery order: pooled slope of standardized x on log k, mean standardized x by k bucket
  C  few visits: per child, V(n) -> V regression (R^2, residual sd); per root, (mean, sd) estimated from V(n) of all
     turns / of the first K turns, then the top-j error of the normal fit
  D  homogenization: standardized top-j order statistics across roots vs the normal expectation (spread = how
     root-specific the top end is)
  E  static (the turn's sink value in the root's tree) and the 1-visit value vs V
Usage: sweep_dist.py sweep.jsonl"""
import collections, json, sys
import numpy as np
from scipy import stats

rows = [json.loads(l) for l in open(sys.argv[1])]
roots = collections.defaultdict(list)
for r in rows:
    roots[r["root"]].append(r)


def logit(v):
    v = np.clip(np.asarray(v, float), 1e-3, 1 - 1e-3)
    return np.log(v / (1 - v))


def sig(x):
    return 1 / (1 + np.exp(-x))


def value_at(r, n):
    """A turn's value after n visits of its own search (known turns: their value)."""
    if r.get("known") is not None:
        return r["known"]
    t = [v for c, v, _ in r["traj"] if c <= n]
    return t[-1] if t else None


cps = sorted({c for r in rows if r.get("traj") for c, _, _ in r["traj"]})
NF = cps[-1]
TOPJ = [1, 2, 3, 5, 10]


def normal_top(mu, sd, m, j):
    """Expected j-th largest of m normal draws (Blom's approximation)."""
    return mu + sd * stats.norm.ppf((m - j + 1 - 0.375) / (m + 0.25))


R = {}
for i, rs in roots.items():
    rs = sorted(rs, key=lambda r: r["k"])
    V = np.array([value_at(r, NF) for r in rs], float)
    if len(V) < 15:
        continue
    R[i] = dict(rs=rs, V=V, x=logit(V), k=np.array([r["k"] for r in rs]))
print(f"{len(R)} roots (>= 15 turns), {sum(len(d['V']) for d in R.values())} turns, value at {NF} visits; "
      f"turns per root median {np.median([len(d['V']) for d in R.values()]):.0f}")

print("\nA. per-root shape of x = logit(V) and the 2-scalar normal fit's top end")
sh = np.array([(d["x"].std(), stats.skew(d["x"]), stats.kurtosis(d["x"])) for d in R.values()])
print(f"   sd median {np.median(sh[:, 0]):.2f} [{np.percentile(sh[:, 0], 10):.2f}, {np.percentile(sh[:, 0], 90):.2f}]   "
      f"skew median {np.median(sh[:, 1]):+.2f}   excess kurtosis median {np.median(sh[:, 2]):+.2f}")
err = collections.defaultdict(list)
for d in R.values():
    x, m = np.sort(d["x"])[::-1], len(d["x"])
    for j in TOPJ:
        if j <= m:
            err[j].append(sig(normal_top(d["x"].mean(), d["x"].std(), m, j)) - sig(x[j - 1]))
print("   normal fit on all turns, predicted - actual top-j value: " +
      "  ".join(f"j={j} {np.mean(e):+.3f} (mae {np.mean(np.abs(e)):.3f})" for j, e in err.items()))
# a fit on the top half only (the user: fit mostly on the top end)
err = collections.defaultdict(list)
for d in R.values():
    x, m = np.sort(d["x"])[::-1], len(d["x"])
    h = m // 2
    q = stats.norm.ppf((m - np.arange(1, h + 1) + 1 - 0.375) / (m + 0.25))  # expected z of the top h
    b, a = np.polyfit(q, x[:h], 1)
    for j in TOPJ:
        if j <= m:
            err[j].append(sig(a + b * q[j - 1]) - sig(x[j - 1]))
print("   normal fit on the top half (QQ line), predicted - actual: " +
      "  ".join(f"j={j} {np.mean(e):+.3f} (mae {np.mean(np.abs(e)):.3f})" for j, e in err.items()))

print("\nB. discovery order k")
zs, lk = [], []
for d in R.values():
    zs.append((d["x"] - d["x"].mean()) / max(d["x"].std(), 1e-6))
    lk.append(np.log(d["k"]))
z, l = np.concatenate(zs), np.concatenate(lk)
print(f"   pooled slope of standardized x on log k {np.polyfit(l, z, 1)[0]:+.3f} (corr {np.corrcoef(l, z)[0, 1]:+.3f})")
kb = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 127), (128, 10 ** 6)]
kk = np.concatenate([d["k"] for d in R.values()])
print("   mean standardized x by k: " + "  ".join(f"{a}-{b if b < 10 ** 6 else 'up'}: {z[(kk >= a) & (kk <= b)].mean():+.2f} ({((kk >= a) & (kk <= b)).sum()})"
                                             for a, b in kb if ((kk >= a) & (kk <= b)).sum()))
top1k = [int(d["k"][np.argmax(d["x"])]) for d in R.values()]
print(f"   discovery index of each root's best turn: median {np.median(top1k):.0f}, {', '.join(map(str, sorted(top1k)))}")

print("\nC. few visits")
for n in [c for c in cps if c < NF]:
    a = np.array([value_at(r, n) for d in R.values() for r in d["rs"]], float)
    b = np.concatenate([d["V"] for d in R.values()])
    xa, xb = logit(a), logit(b)
    s, c0 = np.polyfit(xa, xb, 1)
    res = xb - (c0 + s * xa)
    # per-root (mean, sd) from V(n), then the top-j of V
    e1, e2 = collections.defaultdict(list), collections.defaultdict(list)
    for d in R.values():
        xn = logit([value_at(r, n) for r in d["rs"]])
        x, m = np.sort(d["x"])[::-1], len(d["x"])
        # calibrated through the pooled V(n) -> V map
        xc = c0 + s * xn
        for j in TOPJ:
            if j <= m:
                e1[j].append(sig(normal_top(xc.mean(), np.sqrt(max(xc.var() + res.var(), 1e-6)), m, j)) - sig(x[j - 1]))
                # only the first 16 turns at n visits
                f = xc[:16]
                e2[j].append(sig(normal_top(f.mean(), np.sqrt(max(f.var() + res.var(), 1e-6)), m, j)) - sig(x[j - 1]))
    print(f"   n={n:3d}: logit V ~ {c0:+.2f} + {s:.2f} logit V(n)  R^2 {1 - res.var() / xb.var():.3f}  resid sd {res.std():.3f} (logit)  |  "
          f"top-j mae, all turns: " + " ".join(f"{np.mean(np.abs(e1[j])):.3f}" for j in TOPJ) +
          "  first 16: " + " ".join(f"{np.mean(np.abs(e2[j])):.3f}" for j in TOPJ))

print("\nD. homogenization: standardized top-j (z) across roots vs the normal expectation")
for j in TOPJ:
    zj, ez = [], []
    for d in R.values():
        x, m = np.sort(d["x"])[::-1], len(d["x"])
        if j <= m:
            zj.append((x[j - 1] - d["x"].mean()) / d["x"].std())
            ez.append(stats.norm.ppf((m - j + 1 - 0.375) / (m + 0.25)))
    print(f"   j={j:2d}: z mean {np.mean(zj):.2f} sd {np.std(zj):.2f}  (normal expects {np.mean(ez):.2f})")

print("\nE. static and first-visit values vs V")
st = np.array([r["static"] if r.get("static") is not None else np.nan for d in R.values() for r in d["rs"]], float)
v1 = np.array([value_at(r, cps[0]) for d in R.values() for r in d["rs"]], float)
V = np.concatenate([d["V"] for d in R.values()])
ok = ~np.isnan(st)
print(f"   corr(logit static, logit V) {np.corrcoef(logit(st[ok]), logit(V[ok]))[0, 1]:.3f}; corr(logit V(1), logit V) {np.corrcoef(logit(v1), logit(V))[0, 1]:.3f}; "
      f"corr(static, V(1)) {np.corrcoef(logit(st[ok]), logit(v1[ok]))[0, 1]:.3f}")
print(f"   mean static {np.nanmean(st):.3f}, V(1) {v1.mean():.3f}, V {V.mean():.3f}")
wr = [np.corrcoef(logit(np.array([r['static'] for r in d['rs']], float)), d['x'])[0, 1] for d in R.values()
      if all(r.get('static') is not None for r in d['rs'])]
print(f"   within-root corr(static, V) median {np.median(wr):.3f}")
