"""Tier-2 by phase (2026-10-25: would reuse (rp), an unphased lattice, quick descent or early cheap leaf visits help?)

On the saved max-backup trees (16k visits, gen1365) and their root lattices. The lattice is phased: fates, then
moves, then spawns. A root turn's fate variables are the mask of its pre0 lattice node (fates complete), fates +
moves the mask of pre1. Searched value = the shrink-to-own (n0=1) max at 16k, root mover's side; static = the
turn's own net value.

A. Compute by phase: root-lattice expansions by the stage of the expanded node; kid-prior concentration (largest
   within-variable prior) by stage, i.e. where quick descent's greedy chains would apply.
B. How much each phase decides: variance of the turns' searched values between groups of turns sharing their fates
   (and fates + moves) vs within; distinct fate / fate+move configurations among the turns.
C. Reuse: is the eventual best's fate (fate+move) prefix one of the early top turns' prefixes? (rp1 / rp2 search
   new completions of exactly those prefixes.)
D. Early values along a descent (the trace: kid values after d commitments): corr of the value at the end of the
   fates, of the moves, and of the complete turn (static) with the searched value; and the share of the eventual
   top-10% turns a cut at the 50% worst partial value after fates would have aborted.
"""
import glob, os, sys, collections
import numpy as np

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as m

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p]
MINV = int(os.environ.get("MINV", 4))
K = int(os.environ.get("K", 32))
N0 = 1.0
NONE = 2**32 - 1

exp_stage = collections.Counter()
conc = collections.defaultdict(list)
dom = collections.defaultdict(list)
varshare = collections.defaultdict(list)
ncfg = collections.defaultdict(list)
reuse = collections.defaultdict(list)
early = collections.defaultdict(list)
abort = collections.defaultdict(list)
cost = collections.defaultdict(list)
st = collections.Counter()


def popcount(x):
    return bin(int(x)).count("1")


for p in files:
    t = m.load(p)
    L = m.load_lattices(p.replace(".bin.zst", ".lat.bin.zst"))
    if 0 not in L:
        continue
    lat = L[0]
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
    allk = sorted(t.kids[0], key=lambda c: born[c])
    ks = [c for c in allk if n[c] >= MINV and np.isnan(t.terminal[c])]
    if len(ks) < K + 8:
        continue
    pre0 = t.nodes["pre0"]
    pre1 = t.nodes["pre1"]
    masks = lat.nodes["mask"]
    f_m = [int(masks[pre0[c]]) for c in ks if pre0[c] != NONE]
    fm_m = [int(masks[pre1[c]]) for c in ks if pre1[c] != NONE]
    if not f_m or not fm_m:
        st["no prefix"] += 1
        continue
    F = collections.Counter(f_m).most_common(1)[0][0]
    FM = collections.Counter(fm_m).most_common(1)[0][0]
    st["roots"] += 1
    nf, nm = popcount(F), popcount(FM) - popcount(F)
    st["fate vars"] += nf
    st["move vars"] += nm
    # A: expansions and prior concentration by stage
    def stage(mask):
        mask = int(mask)
        if (mask | F) == F and mask != F:
            return "fates"
        if (mask | FM) == FM and mask != FM:
            return "moves" if (mask & F) == F or nf == 0 else "fates"
        return "spawns"
    exp_ix = np.nonzero(lat.nodes["expanded"])[0]
    expd = lat.nodes["expanded"].astype(bool)
    per = collections.Counter()
    for j in exp_ix:
        s = stage(masks[j])
        per[s] += 1
        kd = lat.kids(j)
        if len(kd) == 0:
            continue
        # descents through this node: its expanded kids, and whether the top-prior kid (of the kids' variables
        # with the most prior mass on one choice) is among them
        kn = kd["node"]
        ok = kn != NONE
        ek = np.zeros(len(kd), bool)
        ek[ok] = expd[kn[ok].astype(np.int64)]
        dom[s + " expanded kids"].append(ek.sum())
        if ek.any():
            dom[s + " top-prior kid expanded"].append(ek[int(np.argmax(kd["logp"]))])
            dom[s + " expanded kids that are their variable's top prior"].append(
                np.mean([kd["logp"][i] >= kd["logp"][kd["var"] == kd["var"][i]].max() - 1e-6 for i in np.nonzero(ek)[0]]))
        for var in np.unique(kd["var"]):
            pr = np.exp(kd["logp"][kd["var"] == var])
            if len(pr) > 1:
                conc[s].append(pr.max())
    tot = sum(per.values())
    for s in per:
        exp_stage[s] += per[s]
    cost["expansions per turn found"].append(tot / max(len(allk), 1))
    cost["turns found"].append(len(allk))
    cost["expanded lattice nodes"].append(tot)
    # B: variance shares
    sv = np.array([1 - v[c] for c in ks])
    stv = np.array([1 - own[c] for c in ks])
    cm = [dict(t.commits(c)) for c in ks]
    fvars = [x for x in range(64) if F >> x & 1]
    mvars = [x for x in range(64) if (FM >> x & 1) and not (F >> x & 1)]
    fkey = [tuple(d.get(x, 255) for x in fvars) for d in cm]
    fmkey = [tuple(d.get(x, 255) for x in fvars + mvars) for d in cm]
    for name, key in (("fates", fkey), ("fates+moves", fmkey)):
        g = collections.defaultdict(list)
        for k_, x in zip(key, sv):
            g[k_].append(x)
        tot_ss = ((sv - sv.mean()) ** 2).sum()
        within = sum(((np.array(xs) - np.mean(xs)) ** 2).sum() for xs in g.values())
        varshare[name].append(1 - within / max(tot_ss, 1e-12))
        multi = [xs for xs in g.values() if len(xs) >= 2]
        if multi:
            ncfg[name + ": within-group sd (groups of 2+) / overall sd"].append(
                np.sqrt(np.mean([np.var(xs, ddof=1) for xs in multi])) / max(sv.std(), 1e-9))
            ncfg[name + ": share of turns in groups of 2+"].append(sum(len(xs) for xs in multi) / len(ks))
        ncfg[name].append(len(g) / len(ks))
        # the best turn per group vs the best overall: is the group best usually near the overall best?
    # C: reuse potential
    b = int(np.argmax(sv))
    if b >= K:
        st["best late"] += 1
        for name, key in (("fates", fkey), ("fates+moves", fmkey)):
            top = np.argsort(-sv[:K])[:4]
            reuse[name + " = an early top-4's"].append(key[b] in {key[i] for i in top})
            reuse[name + " = any early turn's"].append(key[b] in set(key[:K]))
            # its own value vs the best early turn sharing its prefix
            same = [i for i in range(K) if key[i] == key[b]]
            if same:
                reuse[name + ": gain over best early same-prefix turn"].append(sv[b] - max(sv[i] for i in same))
    # D: early values along the descent
    pf, pm = [], []
    for c in ks:
        tr = t.trace(c)
        dv = {d: x for d, x in tr}
        pf.append(dv.get(nf, np.nan))
        pm.append(dv.get(nf + nm, np.nan))
    pf, pm = np.array(pf), np.array(pm)
    for name, x in (("after fates", pf), ("after moves", pm), ("complete turn (static)", stv)):
        ok = ~np.isnan(x)
        if ok.sum() > 8 and x[ok].std() > 1e-9:
            early[name].append(np.corrcoef(x[ok], sv[ok])[0, 1])
    ok = ~np.isnan(pf)
    if ok.sum() > 16:
        top = sv[ok] >= np.quantile(sv[ok], 0.9)
        cut = pf[ok] < np.median(pf[ok])
        abort["top-10% turns aborted by a median cut after fates"].append(np.mean(cut[top]))
        cutm = pm[ok] < np.nanmedian(pm[ok]) if (~np.isnan(pm[ok])).all() else None
        if cutm is not None:
            abort["top-10% turns aborted by a median cut after moves"].append(np.mean(cutm[top]))
print(f"{st['roots']} roots ({st['no prefix']} without phase prefixes); fate vars {st['fate vars'] / st['roots']:.1f}, "
      f"move vars {st['move vars'] / st['roots']:.1f} per root; turns with >= {MINV} visits")
print("\nA. root-lattice expansions by stage of the expanded node:",
      ", ".join(f"{s} {exp_stage[s] / sum(exp_stage.values()):.0%}" for s in ("fates", "moves", "spawns")))
for k_, xs in cost.items():
    print(f"   {k_:28s} mean {np.mean(xs):.1f}  median {np.median(xs):.1f}")
print("   largest within-variable prior at expanded nodes (share of variables with max prior >= 0.9 / >= 0.99; median):")
for s in ("fates", "moves", "spawns"):
    a = np.array(conc[s])
    if len(a):
        print(f"      {s:7s} {np.mean(a >= 0.9):.2f} / {np.mean(a >= 0.99):.2f}; median {np.median(a):.3f} (n {len(a)})")
print("\nB. share of the turns' searched-value variance between groups sharing a prefix; distinct prefixes per turn")
for k_ in varshare:
    print(f"   {k_:12s} between {np.mean(varshare[k_]):.2f}   distinct/turns {np.mean(ncfg[k_]):.2f}")
for k_ in ncfg:
    if ":" in k_:
        print(f"   {k_:58s} {np.mean(ncfg[k_]):.2f}")
print("   descents through expanded nodes, by stage:")
for k_ in sorted(dom):
    print(f"      {k_:58s} {np.mean(dom[k_]):.2f}")
print(f"\nC. eventual best found after the first {K}: {st['best late']} roots")
for k_, xs in reuse.items():
    print(f"   {k_:50s} {np.mean(xs):+.3f} (n {len(xs)})" if "gain" in k_ else f"   {k_:50s} {np.mean(xs):.2f}")
print("\nD. corr with the searched value (per root, mean)")
for k_, xs in early.items():
    print(f"   {k_:24s} {np.mean(xs):+.3f} (n {len(xs)})")
for k_, xs in abort.items():
    print(f"   {k_:50s} {np.mean(xs):.2f}")
