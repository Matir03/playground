"""Train the quantized tier-2 NNUE (nnue8.rs, 2026-10-30) on rw-value --dump rows, and export it.

Rows (randwiden::DUMP_ROW): bucket (layer stack: 0 fates, 1 moves, 2 spawns, 3 complete turn), the child step state's
lattice-view features (planes x cells) and scalars, and the teacher's value (tier-2 node value; tier-1 value of a
complete turn; 0 = an illegal declaration).

Inputs are all sparse, as in Stockfish: the 1225 plane-cell features plus one-hot scalar buckets (money 2 x 32,
reinforcements 10 x 8, turns left 32) = 1401 features (scalar_features() here == nnue8.rs feats_of()).

The float model is the quantized one exactly (nnue8.rs): a = FT(x) (1.0 = 255 in int16); t = clamp(a1,0,1) clamp(a2,0,1)
over the two halves; per stack y0 = W0 t + b0 (16; y0[15] passthrough); h = [clamp(y0,0,1)^2 * 127/128, clamp(y0,0,1)]
(15 + 15); y1 = clamp(W1 h + b1, 0, 1); out = W2 y1 + b2 + y0[15]; value = sigmoid(out). Weights of fc0..fc2 are kept in
[-127/64, 127/64] (int8 at scale 64); FT weights and bias in [-1, 1] (int16 sums of <= 110 rows cannot overflow).
Usage: n8train.py --rows a.bin b.bin --out DIR [--l1 1024] [--epochs 8]"""
import argparse, json, os, struct, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--rows", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--l1", type=int, default=1024)
ap.add_argument("--epochs", type=float, default=8)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--holdout", type=float, default=0.03, help="the last share of each rows file (mostly unseen positions)")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(1)
os.makedirs(args.out, exist_ok=True)

MAX_ACTIVE, N_SC = 96, 16
ROW = np.dtype([("b", "u1"), ("n", "u1"), ("act", "<u2", (MAX_ACTIVE,)), ("sc", "<f4", (N_SC,)), ("v", "<f4")])
assert ROW.itemsize == 2 + 2 * MAX_ACTIVE + 4 * N_SC + 4
BASE = 1225
N_FEAT = BASE + 176
MAXF = MAX_ACTIVE + 13


def scalar_features(sc):
    """[N, 13] one-hot bucket indices for the scalars (nnue8.rs feats_of mirrors this)."""
    m = np.clip(np.rint(sc[:, 0:2] * 10), 0, 31).astype(np.int64) + np.array([0, 32])
    r = np.clip(np.rint(sc[:, 2:12]), 0, 7).astype(np.int64) + 64 + 8 * np.arange(10)
    t = np.clip(np.rint(sc[:, 12:13] * 30), 0, 31).astype(np.int64) + 144
    return BASE + np.concatenate([m, r, t], 1)


parts = [np.fromfile(p, dtype=ROW) for p in args.rows]
rows = np.concatenate(parts)
print(f"{len(rows)} rows; buckets {np.bincount(rows['b'], minlength=4).tolist()}; value mean {rows['v'].mean():.3f}, "
      f"zeros (illegal) {(rows['v'] == 0).mean():.3f}", flush=True)
dev = args.device
off = np.cumsum([0] + [len(x) for x in parts])
ho = np.concatenate([np.arange(off[k + 1] - int(len(parts[k]) * args.holdout), off[k + 1]) for k in range(len(parts))])
tr = np.setdiff1d(np.arange(len(rows)), ho)
nho = len(ho)


def batch(idx):
    """Rows idx -> (features [n, 109] long, bucket, value) on the device, built per batch (all at once would be ~17 GB)."""
    r = rows[np.sort(idx)]
    act = r["act"].astype(np.int64)
    act = np.where(np.arange(MAX_ACTIVE)[None, :] < r["n"][:, None], act, N_FEAT)
    f = np.concatenate([act, scalar_features(r["sc"])], 1)
    t = lambda a: torch.from_numpy(a).to(dev, non_blocking=True)
    return t(f), t(r["b"].astype(np.int64)), t(r["v"].astype(np.float32))


H = args.l1
WMAX = 127 / 64


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.ft = nn.EmbeddingBag(N_FEAT + 1, H, mode="sum", padding_idx=N_FEAT)
        s.ft_b = nn.Parameter(torch.full((H,), 0.25))
        nn.init.normal_(s.ft.weight, 0, 0.02)
        with torch.no_grad():
            s.ft.weight[N_FEAT] = 0
        s.fc0 = nn.ModuleList([nn.Linear(H // 2, 16) for _ in range(4)])
        s.fc1 = nn.ModuleList([nn.Linear(30, 32) for _ in range(4)])
        s.fc2 = nn.ModuleList([nn.Linear(32, 1) for _ in range(4)])

    def forward(s, x, b):
        a = s.ft(x) + s.ft_b
        t = a[:, : H // 2].clamp(0, 1) * a[:, H // 2 :].clamp(0, 1)
        out = torch.zeros(len(x), device=x.device)
        for k in range(4):
            m = b == k
            if not m.any():
                continue
            y0 = s.fc0[k](t[m])
            c = y0[:, :15].clamp(0, 1)
            h = torch.cat([c * c * (127 / 128), c], 1)
            y1 = s.fc1[k](h).clamp(0, 1)
            out[m] = s.fc2[k](y1).squeeze(1) + y0[:, 15]
        return out

    def clip(s):
        with torch.no_grad():
            # int16 at 255 = 1.0: <= 109 active rows of |w| <= 1 plus the bias stay inside +-32767
            s.ft.weight.clamp_(-1, 1)
            s.ft_b.clamp_(-1, 1)
            for k in range(4):
                for l in (s.fc0[k], s.fc1[k], s.fc2[k]):
                    l.weight.clamp_(-WMAX, WMAX)


net = Net().to(dev)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
steps = int(args.epochs * len(tr) / args.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)


def evaluate():
    net.eval()
    os_, ys, bs = [], [], []
    with torch.no_grad():
        for i in range(0, nho, 65536):
            x, b, y = batch(ho[i : i + 65536])
            os_.append(net(x, b))
            ys.append(y)
            bs.append(b)
    net.train()
    o, y, bb = torch.cat(os_).cpu(), torch.cat(ys).cpu(), torch.cat(bs).cpu()
    bce = F.binary_cross_entropy_with_logits(o, y).item()
    yc = y.clamp(1e-6, 1 - 1e-6)
    ent = -(yc * yc.log() + (1 - yc) * (1 - yc).log()).mean().item()
    p = torch.sigmoid(o)
    corr = np.corrcoef(p.numpy(), y.numpy())[0, 1]
    by = " ".join(f"b{k} mae {(p[bb == k] - y[bb == k]).abs().mean().item():.3f}" for k in range(4) if (bb == k).any())
    ill = y == 0
    il = f" | illegal rows: mean p {p[ill].mean().item():.3f}" if ill.any() else ""
    return f"holdout bce excess {bce - ent:.4f}, corr {corr:.4f}, mae {(p - y).abs().mean().item():.4f} | {by}{il}"


t0 = time.time()
p = 0
rng = np.random.default_rng(1)
ptr = rng.permutation(tr)
for step in range(steps):
    if p + args.batch > len(ptr):
        ptr, p = rng.permutation(tr), 0
    x, b, y = batch(ptr[p : p + args.batch])
    p += args.batch
    loss = F.binary_cross_entropy_with_logits(net(x, b), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    net.clip()
    if (step + 1) % max(steps // 10, 1) == 0 or step + 1 == steps:
        print(f"step {step + 1}/{steps} ({time.time() - t0:.0f}s) loss {loss.item():.4f} | {evaluate()}", flush=True)
torch.save(net.state_dict(), os.path.join(args.out, "n8.pt"))

# Export (nnue8.rs Net8::load): magic N8NN, u32 l1, n_feat, stacks; ft_w i16 [n_feat][l1]; ft_b i16 [l1]; per stack
# fc0_w i8 in the blocked order [(chunk * 16 + o) * 4 + k] over l1/2 inputs, fc0_b i32 [16], fc1_w i8 blocked over 32
# inputs (30 + 2 zero) x 32 outputs, fc1_b i32 [32], fc2_w i8 [32], fc2_b i32.
sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
q16 = lambda w: np.clip(np.rint(w * 255), -32767, 32767).astype("<i2")
q8 = lambda w: np.clip(np.rint(w * 64), -127, 127).astype("i1")
qb = lambda b: np.rint(b * 64 * 127).astype("<i4")


def blocked(w, n_in):
    """[out, in] -> Stockfish's 4-input blocked order [(in // 4) * out + o] * 4 + in % 4."""
    out = w.shape[0]
    wp = np.zeros((out, n_in), np.float32)
    wp[:, : w.shape[1]] = w
    return q8(wp.reshape(out, n_in // 4, 4).transpose(1, 0, 2)).reshape(-1)


with open(os.path.join(args.out, "n8.bin"), "wb") as fh:
    fh.write(b"N8NN" + struct.pack("<3I", H, N_FEAT, 4))
    fh.write(q16(sd["ft.weight"][:N_FEAT]).tobytes())
    fh.write(q16(sd["ft_b"]).tobytes())
    for k in range(4):
        fh.write(blocked(sd[f"fc0.{k}.weight"], H // 2).tobytes())
        fh.write(qb(sd[f"fc0.{k}.bias"]).tobytes())
        fh.write(blocked(sd[f"fc1.{k}.weight"], 32).tobytes())
        fh.write(qb(sd[f"fc1.{k}.bias"]).tobytes())
        fh.write(q8(sd[f"fc2.{k}.weight"].reshape(-1)).tobytes())
        fh.write(qb(sd[f"fc2.{k}.bias"]).tobytes())
# parity cases: float model outputs on holdout rows (the Rust integer net should be close, not equal)
with open(os.path.join(args.out, "parity.jsonl"), "w") as fh, torch.no_grad():
    net.eval()
    x, b, y = batch(ho[:300])
    o = net(x, b).cpu()
    for k in range(len(o)):
        f = [int(v) for v in x[k].tolist() if v != N_FEAT]
        fh.write(json.dumps({"feats": f, "bucket": int(b[k]), "logit": float(o[k]), "target": float(y[k])}) + "\n")
json.dump({"l1": H, "n_feat": N_FEAT, "rows": len(rows), "final": evaluate()}, open(os.path.join(args.out, "meta.json"), "w"))
print("exported", os.path.join(args.out, "n8.bin"))
