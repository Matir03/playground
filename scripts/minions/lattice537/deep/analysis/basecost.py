"""Cost of moving the self-play base one commitment at a time (topping each base up to BUDGET tier-1 visits,
the parent's visits under the chosen commitment counting toward it), simulated on the deep trees' root visit
distributions: at each step pick an undecided (variable, choice) with probability proportional to the visits
below it, inherit that share, and continue inside it. Uses the 32k-visit distributions as a stand-in for the
re-searched ones."""
import glob, sys, numpy as np
sys.path.insert(0, '/home/matir/playground/python')
import minions_t1tree as m

T = '/home/matir/playground/data/models/minions/lattice537/deep/run32k/trees'
files = [p for p in sorted(glob.glob(T + '/pos_*.bin.zst')) if '.lat.' not in p][:int(sys.argv[1]) if len(sys.argv) > 1 else 120]
B = 8000
rng = np.random.default_rng(0)
tot, steps, firstf, allf = [], [], [], []
for p in files:
    t = m.load(p)
    r = t.kids[0]
    if len(r) < 3:
        continue
    vis = np.array([float(t.n[c]) for c in r])
    keys = [dict((v, cc) for v, cc in t.commits(c) if v < 64) for c in r]
    for rep in range(4):
        alive = np.ones(len(r), bool)
        decided = set()
        cost, k = B, 0          # the root base: a full BUDGET of visits
        while True:
            w = vis * alive
            if w.sum() <= 0:
                break
            opts = {}
            for a in np.flatnonzero(alive):
                for v, c in keys[a].items():
                    if v not in decided:
                        opts[(v, c)] = opts.get((v, c), 0.0) + w[a]
            if not opts:
                break
            items = list(opts.items())
            pw = np.array([x[1] for x in items])
            (v, c), wv = items[rng.choice(len(items), p=pw / pw.sum())]
            f = wv / w.sum()
            allf.append(f)
            if k == 0:
                firstf.append(f)
            cost += B * (1 - f)
            decided.add(v)
            alive &= np.array([kd.get(v) == c for kd in keys])
            k += 1
            if alive.sum() <= 1:
                break
        tot.append(cost); steps.append(k)
tot, steps = np.array(tot), np.array(steps)
print(f'{len(files)} trees x 4 walks, budget {B} per base')
print(f'commit steps per turn: mean {steps.mean():.1f} median {np.median(steps):.0f}')
print(f'inherited share: first step mean {np.mean(firstf):.2f}, all steps mean {np.mean(allf):.2f} (median {np.median(allf):.2f})')
print(f'tier-1 visits per turn: mean {tot.mean():.0f}, median {np.median(tot):.0f}, p90 {np.percentile(tot, 90):.0f}  (= {tot.mean()/800:.0f}x the current 800/turn)')
