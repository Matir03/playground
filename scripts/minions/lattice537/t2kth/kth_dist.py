"""k-th birth CDFs (2026-10-28, user): what the held-out kids' targets and the kth head's predictions look like.
Input: the learner's --kth-dump .npz (per held-out kid: head outputs a, b, c, d -- location a + b log k, log-scale
c + d log k, logit scale -- and the first 8 births' targets: the turn's tier-1 CDF location and scale, and its static
value, logit). Reports by birth k: the targets (location mean, spread across kids, mean scale, static), the head's
predictions, the held-out KL (head vs a per-k pooled logit-normal fitted to these very targets), and calibration (the
share of target locations within one predicted sd; the PIT of the target location). Usage: kth_dist.py dump.npz"""
import sys
import numpy as np
from scipy import stats

z = np.load(sys.argv[1])
o, t = z["out"], z["target"]
K = t.shape[1]
lk = np.log(np.arange(1, K + 1))[None, :]
mp = o[:, :1] + o[:, 1:2] * lk
sp = np.exp(np.clip(o[:, 2:3] + o[:, 3:4] * lk, -4, 2))
mt, st, xs = t[..., 0], np.maximum(t[..., 1], 0.02), t[..., 2]
ok = ~np.isnan(mt) & ~np.isnan(st)


def kl(mt, st, mp, sp):
    return np.log(sp / st) + (st ** 2 + (mt - mp) ** 2) / (2 * sp ** 2) - 0.5


print(f"{len(o)} held-out kids; births per kid: mean {ok.sum(1).mean():.2f}, with >= 1: {ok[:, 0].mean():.3f}, with all {K}: {ok.all(1).mean():.3f}")
print(f"{'k':>2s} {'n':>7s} | {'target loc':>10s} {'sd across':>9s} {'scale':>6s} {'static':>7s} {'corr(loc,static)':>16s} | "
      f"{'pred loc':>8s} {'pred sd':>7s} | {'KL head':>7s} {'KL pooled':>9s} | {'within 1sd':>10s} {'PIT mean':>8s}")
tot = np.zeros(2)
for k in range(K):
    m = ok[:, k]
    if m.sum() < 50:
        continue
    a, b, s_, x = mt[m, k], st[m, k], sp[m, k], xs[m, k]
    # pooled: one logit-normal per k, moment-matched to the mixture of these targets
    pm, ps = a.mean(), np.sqrt((b ** 2).mean() + a.var())
    kh, kp = kl(a, b, mp[m, k], s_).mean(), kl(a, b, pm, ps).mean()
    tot += np.array([kh, kp]) * m.sum()
    pit = stats.norm.cdf((a - mp[m, k]) / s_)
    print(f"{k + 1:2d} {m.sum():7d} | {a.mean():+10.3f} {a.std():9.3f} {b.mean():6.3f} {np.nanmean(x):+7.3f} {np.corrcoef(a, x)[0, 1]:16.3f} | "
          f"{mp[m, k].mean():+8.3f} {s_.mean():7.3f} | {kh:7.4f} {kp:9.4f} | {np.mean(np.abs(a - mp[m, k]) < s_):10.3f} {pit.mean():8.3f}")
n = ok.sum()
print(f"all births: KL head {tot[0] / n:.4f}, pooled per k {tot[1] / n:.4f} ({100 * (1 - tot[0] / tot[1]):.0f}% lower)")
print(f"head slopes: location b median {np.median(o[:, 1]):+.3f} [{np.percentile(o[:, 1], 10):+.3f}, {np.percentile(o[:, 1], 90):+.3f}] per log k; "
      f"log-scale d median {np.median(o[:, 3]):+.3f} [{np.percentile(o[:, 3], 10):+.3f}, {np.percentile(o[:, 3], 90):+.3f}]")
# do kids' later births fall below their first? (front-loading inside a kid)
d = mt[:, 1:] - mt[:, :1]
print("target location minus the kid's first birth's, by k: " + " ".join(f"{np.nanmean(d[:, k - 1]):+.3f}" for k in range(1, K)))
