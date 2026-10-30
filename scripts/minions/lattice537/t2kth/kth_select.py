"""k-th best CDF vs today's ranking for tier-2 kid selection (2026-10-29, user), offline on the held-out kids of a
--kth-dump with kid outputs (fitb_kid.npz). Per (record, cell) with >= 2 kids that have a best turn: truth = the kid's
best turn's tier-1 CDF location (k = 1 target, logit for the root mover). Each rule ranks the cell's kids; reported:
top-1 (picked kid holds the cell's best), regret (cell best - picked kid's best, logit), Spearman, all +- SE over
records. Rules: prior (t2 kid logit: production's PUCT prior and the quick descent's pick), value (kid value head),
kth loc (the head's k=1 location), kth P(best >= v*) with v* = the record's best known turn + delta (the user's
greedy tail rule; spread matters more as v* rises). Caveat: the truth comes from a search guided by the prior, so
kids it neglected have truncated (low) bests; kids it never descended have none and are left out -- both favour the
prior. Usage: kth_select.py fitb_kid.npz"""
import sys, collections
import numpy as np
from scipy import stats

z = np.load(sys.argv[1])
o, t, rc, kv = z["out"], z["target"], z["rec_cell"], z["kid"]
truth = t[:, 0, 0]
loc, lsc = o[:, 0], o[:, 2]
sd = np.exp(np.clip(lsc, -4, 2))
has = ~np.isnan(truth)
print(f"{len(o)} held-out kids, {has.mean():.3f} with a best turn")
recs = collections.defaultdict(list)
for i, (r, c) in enumerate(rc):
    recs[int(r)].append(i)
vstar = {r: np.nanmax(truth[ix]) if np.any(has[ix]) else np.nan for r, ix in recs.items()}
DELTAS = (-0.5, 0.0, 0.5, 1.0)
rules = {"prior": lambda ix, r: kv[ix, 0], "value": lambda ix, r: kv[ix, 1], "kth loc": lambda ix, r: loc[ix],
         "kth loc+sd": lambda ix, r: loc[ix] + sd[ix]}
for d in DELTAS:
    rules[f"kth P(>=v*{d:+g})"] = (lambda d: lambda ix, r: stats.norm.logsf((vstar[r] + d - loc[ix]) / sd[ix]))(d)
res = collections.defaultdict(lambda: collections.defaultdict(list))
unexpl = collections.defaultdict(list)
ncell = 0
for (r, c), _ in [((int(a), int(b)), 0) for a, b in np.unique(rc, axis=0)]:
    pass
groups = collections.defaultdict(list)
for i, (r, c) in enumerate(rc):
    groups[(int(r), int(c))].append(i)
for (r, c), ix in groups.items():
    ix = np.array(ix)
    if len(ix) < 2:
        continue
    for name, f in rules.items():
        # Does the rule's pick among ALL the cell's kids land on one never descended?
        unexpl[name].append(not has[ix[np.argmax(f(ix, r))]])
    ix = ix[has[ix]]
    if len(ix) < 2 or np.ptp(truth[ix]) == 0:
        continue
    ncell += 1
    best = truth[ix].max()
    for name, f in rules.items():
        s = f(ix, r)
        p = ix[np.argmax(s)]
        res[name]["top1"].append((r, float(truth[p] == best)))
        res[name]["regret"].append((r, best - truth[p]))
        res[name]["spearman"].append((r, stats.spearmanr(s, truth[ix])[0]))


def mse(rows):
    """Mean and SE clustered by record."""
    by = collections.defaultdict(list)
    for r, x in rows:
        if not np.isnan(x):
            by[r].append(x)
    m = np.mean([x for v in by.values() for x in v])
    tot = np.array([np.sum(v) for v in by.values()])
    cnt = np.array([len(v) for v in by.values()])
    se = np.sqrt(np.sum((tot - m * cnt) ** 2)) / cnt.sum()
    return m, se


print(f"{ncell} cells with >= 2 descended kids, {len(recs)} records; v* = record's best known turn (mean {np.nanmean(list(vstar.values())):+.2f})")
print(f"{'rule':20s} {'top-1':>14s} {'regret':>14s} {'spearman':>14s}  {'picks an undescended kid':>24s}")
for name in rules:
    row = f"{name:20s}"
    for k in ("top1", "regret", "spearman"):
        m, se = mse(res[name][k])
        row += f" {m:7.3f}+-{se:.3f}"
    print(row + f"  {np.mean(unexpl[name]):24.3f}")
print(f"\nrandom pick: top-1 {np.mean([1 / max(has[np.array(ix)].sum(), 1) for ix in groups.values() if has[np.array(ix)].sum() >= 2]):.3f}")
