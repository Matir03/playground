"""Tier-1 value fit by turns left (2026-11-13, user: how well does the net fit near-end positions?).
Scores a net (its tier-1 value = tier 2's node value at the root, as the search reads it) on a generation's t1
records it never trained on, per turns left: BCE vs the search targets, the targets' entropy (BCE's floor),
excess, MSE, and the targets' and predictions' spread; also against the games' results (outcome bits).
Usage: MINIONS_N=10 python value_by_left.py <net dir> <data dir> [t1 arch] [t2 arch]  (CPU)."""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../../python"))
import minions_steps_learner as _sl
import minions_lattice_learner as L

net_dir, data_dir = sys.argv[1], sys.argv[2]
t1_arch = sys.argv[3] if len(sys.argv) > 3 else "pos:128x10"
t2_arch = sys.argv[4] if len(sys.argv) > 4 else "32x4"
torch.set_num_threads(4)
dev = "cpu"
_sl.NORM = L.norm_of(os.path.join(net_dir, "net.pt"))
net1 = L.build_t1(t1_arch)
sd = torch.load(os.path.join(net_dir, "net.pt"), map_location=dev)
if isinstance(net1, L.PosNet):
    sd = L.pos_from_res(sd)
L.load_lenient(net1, sd, "tier 1")
trunk = L.Trunk(net1)
ch, blocks, heads = L.parse_arch(t2_arch)
t2 = L.T2Net(net1.stem[0].out_channels, ch, blocks, True, heads)
L.load_lenient(t2, L.translate_t2(torch.load(os.path.join(net_dir, "t2.pt"), map_location=dev), True), "tier 2")
v1 = L.RootValue(trunk, t2, True).eval()
r1, _, _ = L.load_chunks([os.path.join(data_dir, "t1")])
r1 = r1[L.turn_records(r1)]
xs = _sl.SparseSet(r1, dev)
y = r1["target"].astype(np.float64)
with torch.no_grad():
    p = np.concatenate([torch.sigmoid(v1(xs.dense(torch.arange(i, min(i + 2048, len(r1)))))).numpy() for i in range(0, len(r1), 2048)]).astype(np.float64)
left = 30 - r1["turn"].astype(int)
res = r1["outcome"] & 3  # 1 loss, 2 draw, 3 win, 0 unknown
z = np.where(res == 3, 1.0, np.where(res == 2, 0.5, 0.0))
known = res > 0
eps = 1e-6
pc, yc = np.clip(p, eps, 1 - eps), np.clip(y, eps, 1 - eps)
bce = -(yc * np.log(pc) + (1 - yc) * np.log(1 - pc))
ent = -(yc * np.log(yc) + (1 - yc) * np.log(1 - yc))
print(f"{net_dir} on {data_dir}: {len(r1)} turn-start records, visits median {int(np.median(r1['visits']))}")
print(" left     n   bce  floor excess    mse  rmse  |y-.5| |p-.5|  corr  | vs result: mse(p) mse(y) right(p) right(y)")
def row(lab, m):
    k = m & known
    c = np.corrcoef(p[m], y[m])[0, 1] if m.sum() > 2 else float("nan")
    rp = ((p[k] > 0.5) == (z[k] > 0.5))[z[k] != 0.5].mean() if k.any() else float("nan")
    ry = ((y[k] > 0.5) == (z[k] > 0.5))[z[k] != 0.5].mean() if k.any() else float("nan")
    print(f"{lab:>5} {m.sum():5d} {bce[m].mean():.3f}  {ent[m].mean():.3f}  {(bce[m] - ent[m]).mean():.4f} {((p[m] - y[m]) ** 2).mean():.4f} {np.sqrt(((p[m] - y[m]) ** 2).mean()):.3f}  {np.abs(y[m] - .5).mean():.3f}  {np.abs(p[m] - .5).mean():.3f}  {c:.3f}  |  {((p[k] - z[k]) ** 2).mean():.4f} {((y[k] - z[k]) ** 2).mean():.4f}  {rp:.3f}   {ry:.3f}")
for b in list(range(1, 9)) + [(9, 12), (13, 29)]:
    lo, hi = (b, b) if isinstance(b, int) else b
    row(str(b) if isinstance(b, int) else f"{lo}-{hi}", (left >= lo) & (left <= hi))
row("all", left >= 0)
