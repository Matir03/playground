"""Check that the expansion records' root rows reproduce the stored trunk images (joint trunk+NNUE training needs
the trunk's input per position; it is node_features(root) = the first expansion's parent row of each position).
Usage: trunk_check.py ROWS.exp ROWS.bin.trunk NET.pt [N]"""
import struct, sys, numpy as np, torch
sys.path.insert(0, "python")
import minions_lattice_learner as L, minions_steps_learner as S
MA, NS = S.MAX_ACTIVE, S.N_SCALARS
ROW = 2 + 2 * MA + 4 * NS + 4
exp, trk, net, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 200
roots = {}
with open(exp, "rb") as f:
    while len(roots) < 4 * n:
        if exp.endswith(".exp"):
            h = f.read(4)
            if len(h) < 4: break
            k = struct.unpack("<H", h[:2])[0]
            r = f.read(ROW); f.read(k)
        else:  # a plain rows file: any row of the position (the trunk reads position channels only)
            r = f.read(ROW)
            if len(r) < ROW: break
        na = r[1]; act = np.frombuffer(r[2:2 + 2 * MA], np.uint16)[:na]; sc = np.frombuffer(r[2 + 2 * MA:2 + 2 * MA + 4 * NS], np.float32)
        if exp.endswith(".exp") and int(sc[14]) != 0: continue
        if sc[13] == 1:
            roots.setdefault(int(sc[15]), (act.copy(), sc.copy()))
b = open(trk, "rb").read(); imgs = {}; o = 0
while o < len(b):
    p, ln = struct.unpack_from("<II", b, o); o += 8
    imgs[p] = np.frombuffer(b, np.float16, ln, o).astype(np.float32); o += 2 * ln
keys = [k for k in roots if k in imgs][:n]
print(f"{len(roots)} roots read, {len(imgs)} trunk images, {len(keys)} matched")
net1 = L.build_t1("pos:96x8"); sd = torch.load(net, map_location="cpu"); sd = L.pos_from_res(sd); L.load_lenient(net1, sd, "tier 1")
tr = L.Trunk(net1).eval()
idx = torch.full((len(keys), MA), S.SPARSE_DIM, dtype=torch.int32); scal = torch.zeros(len(keys), NS)
for i, k in enumerate(keys):
    a, s = roots[k]; idx[i, :len(a)] = torch.from_numpy(a.astype(np.int32)); scal[i] = torch.from_numpy(s); scal[i, 13:] = 0
with torch.no_grad():
    h, _ = tr(L.dense_x(idx, scal))
h = h.reshape(len(keys), -1).numpy(); ref = np.stack([imgs[k] for k in keys])
err = np.abs(h - ref); print(f"trunk image |ours - stored|: mean {err.mean():.4f}, max {err.max():.4f}; stored mean |x| {np.abs(ref).mean():.4f}; corr {np.corrcoef(h.ravel(), ref.ravel())[0,1]:.5f}")
