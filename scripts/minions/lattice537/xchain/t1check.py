"""Do harvested tier-1 targets agree with a net's predictions? (2026-10-25: exclusive large-tree data showed root
excess 0.147.) Per visit bucket: target mean, prediction mean, corr, BCE excess. A perspective bug shows as
negative corr in a bucket. Usage: t1check.py NETDIR DATADIR [DATADIR...]"""
import os, sys
import numpy as np, torch
sys.path.insert(0, "python")
import minions_lattice_learner as L
net, data = sys.argv[1], sys.argv[2:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
r1, _, _ = L.load_chunks([os.path.join(d, "t1") for d in data])
r1 = r1[L.turn_records(r1)]
xs = L.SparseSet(r1, dev)
ys = torch.from_numpy(r1["target"].astype(np.float32)).to(dev)
vis = r1["visits"].astype(np.int64)
net1 = L.build_t1("pos:96x8").to(dev)
sd = torch.load(os.path.join(net, "net.pt"), map_location=dev)
if isinstance(net1, L.PosNet):
    sd = L.pos_from_res(sd)
net1.load_state_dict(sd)
trunk = L.Trunk(net1).to(dev)
t2 = L.T2Net(net1.stem[0].out_channels, 96, 6, True).to(dev)
t2.load_state_dict(L.translate_t2(torch.load(os.path.join(net, "t2.pt"), map_location=dev), True))
v1 = L.RootValue(trunk, t2, True).eval()
trunk.eval(); t2.eval()
pred = []
with torch.no_grad():
    for i in range(0, len(r1), 4096):
        idx = torch.arange(i, min(i + 4096, len(r1)), device=dev)
        pred.append(torch.sigmoid(v1(xs.dense(idx))).cpu().numpy())
p = np.concatenate(pred); y = ys.cpu().numpy()
print(f"{len(y)} records")
for lo, hi in ((0, 64), (64, 400), (400, 2000), (2000, 4000), (4000, 10**9)):
    m = (vis >= lo) & (vis < hi)
    if m.sum() < 10:
        continue
    yy, pp = y[m].clip(1e-6, 1 - 1e-6), p[m].clip(1e-6, 1 - 1e-6)
    bce = -(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)).mean()
    h = -(yy * np.log(yy) + (1 - yy) * np.log(1 - yy)).mean()
    print(f"visits [{lo},{hi}): n {m.sum():6d}  target {yy.mean():.3f}  pred {pp.mean():.3f}  corr {np.corrcoef(yy, pp)[0, 1]:+.3f}  "
          f"corr(1-y) {np.corrcoef(1 - yy, pp)[0, 1]:+.3f}  excess {bce - h:.3f}")
