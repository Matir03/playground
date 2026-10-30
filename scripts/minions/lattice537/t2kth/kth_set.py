"""Set-level tier-2 allocation replay (2026-10-30, user: tier 2 should pick a SET of candidates over n widenings that
together maximize the chance of finding the best turn; per-cell top-1 is the wrong test). Input: a --kth-dump of
t2e records (lattice-gen --kth-own --rooted-min 16 --rooted-n 0): per held-out kid, the kth head (a, b, c, d), its
prior / value logits and the node value, and its own 16 descents' turn locations in arrival order (the first 16 of
the 24 flat target slots). Per record (all kids of its node, every cell), a policy spends n descents one at a time;
a descent into kid k reveals k's next logged outcome (16 at most per kid). Score: the best location revealed vs the
best of all the record's descents -- regret (logit) and P(found the best), +- SE over records.
Policies: prior greedy (top-prior kid until exhausted), prior round robin, PUCT (per-cell prior softmax / cells,
Q = best revealed, unvisited Q = calibrated kid value, c 1.5: a stand-in for today's tier 2), random, kth loc round
robin, kth EI / kth P(>v*) (next outcome of kid k after j draws ~ N(a + b ln(j+1), exp(c + d ln(j+1))), v* = the best
revealed so far; before any, the best predicted location). Caveat: allocation only at the record's node (real tier 2
chooses at every lattice level); 16 draws per kid cap a kid's share. Usage: kth_set.py s1_kid.npz"""
import sys, collections
import numpy as np
from scipy import stats

z = np.load(sys.argv[1])
o, t, rc, kv = z["out"], z["target"].reshape(len(z["out"]), -1)[:, :16], z["rec_cell"], z["kid"]
NS = [1, 2, 4, 8, 16, 32, 64]
recs = collections.defaultdict(list)
for i, r in enumerate(rc[:, 0]):
    recs[int(r)].append(i)
seqs = [x[~np.isnan(x)] for x in t]
import os
TAKE = os.environ.get("TAKE", "0") == "1"
if TAKE:
    # Hard exclusion (Lattice::take, 2026-10-30): a descent never returns a turn already returned, so a kid's draws are
    # its distinct turns in arrival order; once they run out the kid is exhausted (its next value is 0: user -- a k-th
    # target with fewer than k turns is 0 / -inf).
    def distinct(x):
        out, seen = [], set()
        for v in x:
            k = round(float(v), 4)
            if k not in seen:
                seen.add(k)
                out.append(v)
        return np.array(out)
    seqs = [distinct(x) for x in seqs]
first = np.array([s[0] if len(s) else np.nan for s in seqs])
off = np.nanmean(first - kv[:, 1])  # kid value logit -> location units
sig = lambda x: 1 / (1 + np.exp(-x))
rng = np.random.default_rng(0)


def run(ix, pick):
    """Best revealed location after each n in NS under a policy pick(state) -> kid position."""
    m = len(ix)
    seq = [seqs[i] for i in ix]
    j = np.zeros(m, int)
    best = np.full(m, -np.inf)
    out, vstar = {}, -np.inf
    for step in range(1, max(NS) + 1):
        avail = j < np.array([len(s) for s in seq])
        if avail.any():
            k = pick(ix, j, best, vstar, avail, step)
            x = seq[k][j[k]]
            j[k] += 1
            best[k] = max(best[k], x)
            vstar = max(vstar, x)
        if step in NS:
            out[step] = vstar
    return out


def prior_soft(ix):
    lg, cells = kv[ix, 0], rc[ix, 1]
    p = np.zeros(len(ix))
    for c in np.unique(cells):
        mm = cells == c
        e = np.exp(lg[mm] - lg[mm].max())
        p[mm] = e / e.sum()
    return p / len(np.unique(cells))


def masked_argmax(s, avail):
    s = np.where(avail, s, -np.inf)
    return int(np.argmax(s))


def p_greedy(ix, j, best, vstar, avail, step):
    return masked_argmax(kv[ix, 0], avail)


def p_rr(ix, j, best, vstar, avail, step):
    # fewest draws first, ties by prior
    return masked_argmax(-j * 1e3 + kv[ix, 0], avail)


def p_puct(ix, j, best, vstar, avail, step):
    p = prior_soft(ix)
    q = np.where(j > 0, sig(best), sig(kv[ix, 1] + off))
    return masked_argmax(q + 1.5 * p * np.sqrt(step) / (1 + j), avail)


def p_random(ix, j, best, vstar, avail, step):
    return masked_argmax(rng.random(len(ix)), avail)


def p_kth_rr(ix, j, best, vstar, avail, step):
    return masked_argmax(-j * 1e3 + o[ix, 0], avail)


def nxt(ix, j):
    lj = np.log(j + 1)
    return o[ix, 0] + o[ix, 1] * lj, np.exp(np.clip(o[ix, 2] + o[ix, 3] * lj, -4, 2))


def p_kth_ei(ix, j, best, vstar, avail, step):
    mu, sd = nxt(ix, j)
    v = vstar if np.isfinite(vstar) else mu.max()
    zz = (mu - v) / sd
    return masked_argmax((mu - v) * stats.norm.cdf(zz) + sd * stats.norm.pdf(zz), avail)


def p_kth_p(ix, j, best, vstar, avail, step):
    mu, sd = nxt(ix, j)
    v = vstar if np.isfinite(vstar) else mu.max()
    return masked_argmax(stats.norm.logsf((v - mu) / sd), avail)


POL = {"prior greedy": p_greedy, "prior round robin": p_rr, "PUCT (today-ish)": p_puct, "random": p_random,
       "kth loc round robin": p_kth_rr, "kth EI": p_kth_ei, "kth P(>v*)": p_kth_p}
reg = {k: collections.defaultdict(list) for k in POL}
hit = {k: collections.defaultdict(list) for k in POL}
nrec = 0
for r, ix in recs.items():
    ix = np.array(ix)
    ix = ix[[len(seqs[i]) > 0 for i in ix]]
    if len(ix) < 2:
        continue
    truth = max(seqs[i].max() for i in ix)
    nrec += 1
    for name, f in POL.items():
        res = run(ix, f)
        for n, v in res.items():
            reg[name][n].append(truth - v)
            hit[name][n].append(float(v >= truth))
print(f"TAKE={TAKE}: {nrec} records, kids per record {np.mean([len(v) for v in recs.values()]):.1f}, own descents per kid "
      f"{np.mean([len(s) for s in seqs]):.1f} (distinct turns are fewer); value->location offset {off:+.2f}")
for lab, d in (("regret (logit, best of all descents - best revealed)", reg), ("P(found the record's best)", hit)):
    print(f"\n{lab}")
    print(f"{'policy':22s}" + "".join(f"n={n}".rjust(15) for n in NS))
    for name in POL:
        print(f"{name:22s}" + "".join(f"{np.mean(d[name][n]):7.3f}+-{np.std(d[name][n]) / np.sqrt(len(d[name][n])):.3f}".rjust(15) for n in NS))
