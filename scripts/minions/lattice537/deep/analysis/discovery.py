"""How much does continued widening still find? (2026-10-25, value-of-information widening, strategy 3)

On the saved max-backup trees: for every node with many visits, its children in creation order. For the j-th
proposal: was it the node's eventual best child (by final value with >= 16 visits), and was its first (net) value
within delta of the best first value among the proposals before it? Reported by proposal index j and by the node's
visits when the proposal was made, at the root and below. A widening policy that stops once recent proposals stop
coming close to the best (strategy 3) loses exactly the late discoveries counted here.
"""
import glob, os, sys, collections
import numpy as np

sys.path.insert(0, "/home/matir/playground/python")
import minions_t1tree as m

T = os.environ.get("TREES", "/home/matir/playground/data/models/minions/lattice537/deep/max16k/trees")
files = [p for p in sorted(glob.glob(T + "/pos_*.bin.zst")) if ".lat." not in p]
MINN = int(os.environ.get("MINN", 800))
DELTA = float(os.environ.get("DELTA", 0.05))
BIN = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024]
best_at = collections.defaultdict(lambda: collections.Counter())  # depth -> index bin of the eventual best child
close = collections.defaultdict(lambda: collections.defaultdict(list))  # depth -> bin -> [close?]
lead = collections.defaultdict(list)  # depth -> final value gap: best child found after j>=16 minus best among first 16
nodes = collections.Counter()


def bin_of(j):
    for b in BIN:
        if j <= b:
            return b
    return BIN[-1] + 1


for p in files:
    t = m.load(p)
    N = int(t.n_nodes)
    n = t.n.astype(np.int64)
    logs = [t.log(j) for j in range(N)]
    born = np.array([lg[0][0] if len(lg[0]) else 0 for lg in logs])
    own = np.array([lg[1][0] if len(lg[1]) else np.nan for lg in logs])
    depth = np.zeros(N, dtype=np.int64)
    for j in range(1, N):
        depth[j] = depth[t.parent[j]] + 1
    # final value of each node, bottom-up (children have larger ids than their parent): max16, or with EVAL_N0 the
    # shrink-to-own max (children (n (1 - v) + n0 own) / (n + n0)), which discounts thin noise-max winners
    v16 = own.copy()
    N0 = float(os.environ.get("EVAL_N0", 0))
    for j in range(N - 1, -1, -1):
        if not np.isnan(t.terminal[j]):
            v16[j] = t.terminal[j]
            continue
        if N0 > 0:
            if t.kids[j]:
                v16[j] = max((n[c] * (1 - v16[c]) + N0 * own[j]) / (n[c] + N0) for c in t.kids[j])
            continue
        ks = [c for c in t.kids[j] if n[c] >= 16]
        if ks:
            v16[j] = max(1 - v16[c] for c in ks)
    for x in range(N):
        if n[x] < MINN or not np.isnan(t.terminal[x]) or len(t.kids[x]) < 4:
            continue
        d = min(int(depth[x]), 2)
        nodes[d] += 1
        ks = sorted(t.kids[x], key=lambda c: born[c])
        el = [c for c in ks if n[c] >= 16] if N0 <= 0 else ks
        if not el:
            continue
        sv = lambda c: (n[c] * (1 - v16[c]) + N0 * own[x]) / (n[c] + N0) if N0 > 0 else 1 - v16[c]
        b = max(el, key=sv)
        best_at[d][bin_of(ks.index(b) + 1)] += 1
        first = np.array([1 - own[c] for c in ks])
        for j in range(1, len(ks)):
            close[d][bin_of(j + 1)].append(first[j] >= first[:j].max() - DELTA)
        if len(ks) > 16:
            early = [c for c in ks[:16] if n[c] >= 16] if N0 <= 0 else ks[:16]
            if early:
                lead[d].append(sv(b) - max(sv(c) for c in early))
print(f"{len(files)} trees; nodes with >= {MINN} visits and >= 4 children: " + ", ".join(f"depth {d}: {nodes[d]}" for d in sorted(nodes)))
for d in sorted(nodes):
    tot = sum(best_at[d].values())
    print(f"\n== depth {d if d < 2 else '2+'} ==")
    print("proposal index <=      " + "".join(f"{b:>7d}" for b in BIN) + "   >1024")
    cum = np.cumsum([best_at[d][b] for b in BIN + [BIN[-1] + 1]]) / max(tot, 1)
    print("eventual best found by " + "".join(f"{c:7.2f}" for c in cum))
    print(f"close to best so far (first value within {DELTA}):")
    print("                       " + "".join((f"{np.mean(close[d][b]):7.2f}" if close[d][b] else "      -") for b in BIN + [BIN[-1] + 1]))
    if lead[d]:
        l = np.array(lead[d])
        print(f"final value of the eventual best minus the best of the first 16 proposals: mean {l.mean():+.3f}, "
              f"> 0.02 in {np.mean(l > 0.02):.2f} of nodes (n {len(l)})")
