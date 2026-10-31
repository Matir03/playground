"""Export a t2nnue.py model (OUT/nnue.pt) to the T2NN file t2nnue.rs reads, plus parity cases: the Python model's
outputs on test records, for `minions-engine t2nnue-check`. Usage: t2nnue_export.py OUT_DIR TEST_DATA_DIR [n cases]"""
import json, os, struct, sys
import numpy as np
import torch

sys.path.insert(0, "/home/matir/playground/python")
import minions_lattice_learner as L

out, test = sys.argv[1], sys.argv[2]
ncase = int(sys.argv[3]) if len(sys.argv) > 3 else 200
sd = torch.load(os.path.join(out, "nnue.pt"), map_location="cpu")
f = lambda k: sd[k].float().numpy()
H, l1 = f("feat.weight").shape[1], f("k1.weight").shape[0]
n_feat, n_scal, n_kid = f("feat.weight").shape[0], f("scal.weight").shape[1], f("kid.weight").shape[0]
kid_unit = n_kid == L.CELLS * L.LV_SLOTS * 13
trunk = "tpool.weight" in sd
if "wp" in sd:
    sys.exit("--tfeat models are not exported yet")
arrs = [f("feat.weight"), f("scal.weight"), f("scal.bias"), f("kid.weight")] + ([f("tpool.weight"), f("tpool.bias")] if trunk else []) + [f("k1.weight"), f("k1.bias"), f("k2.weight"),
        f("k2.bias"), f("k3.weight"), f("k3.bias"), f("n1.weight"), f("n1.bias"), f("n2.weight"), f("n2.bias")]
with open(os.path.join(out, "nnue.t2nn"), "wb") as fh:
    fh.write(b"T2NN" + struct.pack("<6I", H, l1, int(kid_unit) | (2 if trunk else 0), n_feat, n_scal, n_kid))
    for a in arrs:
        fh.write(np.ascontiguousarray(a, dtype="<f4").tobytes())
print(f"exported H {H} l1 {l1} kid_unit {kid_unit} trunk {trunk} -> {out}/nnue.t2nn")

# parity cases, computed in float64 numpy from the same weights
r, k = L.load_t2([test], sub="t2")
off = np.cumsum(r["kids"].astype(np.int64)) - r["kids"].astype(np.int64)
sig = lambda x: 1 / (1 + np.exp(-x))
W = {kk: v.double().numpy() for kk, v in sd.items()}
TR = None
if trunk:
    import minions_steps_learner as _sl
    G = "/home/matir/playground/data/models/minions/lattice537/nets/gen1365"
    _sl.NORM = L.norm_of(G + "/net.pt")
    net1 = L.build_t1("pos:96x8")
    L.load_lenient(net1, L.pos_from_res(torch.load(G + "/net.pt", map_location="cpu")), "tier 1")
    tk = L.Trunk(net1).eval()
    n_ = min(ncase, len(r))
    with torch.no_grad():
        h, _ = tk(L.dense(torch.from_numpy(r["ract"][:n_].view(np.int16)), torch.from_numpy(r["rn"][:n_]), torch.from_numpy(r["rscal"][:n_].astype(np.float32))))
    # the GPU hands the search an fp16 image: round the same way
    TR = h.reshape(n_, 96, 49).half().double().numpy()
with open(os.path.join(out, "parity.jsonl"), "w") as fh:
    for i in range(min(ncase, len(r))):
        act = [int(x) for x in r["nact"][i][: r["nn"][i]]]
        sc = r["nscal"][i].astype(np.float64)
        acc = W["scal.weight"] @ sc + W["scal.bias"] + sum(W["feat.weight"][a] for a in act)
        if trunk:
            acc = acc + W["tpool.weight"] @ TR[i].mean(1) + W["tpool.bias"]
        units = np.zeros(L.CELLS, np.int64)
        for a in act:
            if a < 12 * L.CELLS:
                units[a % L.CELLS] = a // L.CELLS + 1
        kids = [(int(c), int(s)) for c, s in zip(k["cell"][off[i]: off[i] + r["kids"][i]], k["slot"][off[i]: off[i] + r["kids"][i]])]
        vals = []
        for c, s in kids:
            fl = c * L.LV_SLOTS + s
            x = np.clip(acc + W["kid.weight"][fl * 13 + units[c] if kid_unit else fl], 0, 1)
            if trunk:
                x = np.concatenate([x, TR[i][:, c]])
            y = np.maximum(W["k1.weight"] @ x + W["k1.bias"], 0)
            y = np.maximum(W["k2.weight"] @ y + W["k2.bias"], 0)
            vals.append(float(sig(W["k3.weight"] @ y + W["k3.bias"])[0]))
        y = np.maximum(W["n1.weight"] @ np.clip(acc, 0, 1) + W["n1.bias"], 0)
        v = float(sig(W["n2.weight"] @ y + W["n2.bias"])[0])
        case = {"act": act, "sc": sc.tolist(), "kids": kids, "values": vals, "value": v}
        if trunk:
            case["trunk"] = TR[i].reshape(-1).tolist()
        fh.write(json.dumps(case) + "\n")
print(f"{min(ncase, len(r))} parity cases")
