"""Per-node slot head (user-approved design, 2026-11-01): ONE NNUE forward per walk node instead of one per option.

The parent's features -> accumulator (EmbeddingBag, as nnue8) -> pairwise product -> per-stage MLP -> h (32). Each
option o of the node's variable (stage s, the variable's cell c, option byte o) reads 3 outputs from a slot embedding
E[s, c, o] (3 x 32) and a bias b[s, o] (3): prior logit (energy), value mean (logit) and value log-sd.

Data: rw-value --dump rows + .prior sidecar + RW_EXP_DUMP expansion records (u16 n, u8 stage, u8 cell, the parent row,
n option bytes; written in the rows' order, so expansion k owns the next n rows). Targets per option: the teacher's
prior logit (KL per expansion, as n8train --energy) and the child's value (BCE on the mean; Gaussian NLL of logit(v)
for the sd, legal children only).

Holdout = positions with id % 33 == 0 (n8train --split-pos), so a per-child control (n8train --energy --split-pos on
the same rows files) is scored on the same expansions: energy KL / top-1 agreement, value corr / mae, sibling top-1
regret, and here also the sd's calibration (coverage of +-1 / +-2 sd; 0.683 / 0.954 if calibrated).

Usage: slottrain.py --data rows_slot.bin [rows_slot2.bin ...] --out DIR [--epochs 3] [--l1 1024]"""
import argparse, os, struct, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", required=True, help="rows files with .prior and .exp beside them (X.bin -> X.exp)")
ap.add_argument("--out", required=True)
ap.add_argument("--l1", type=int, default=1024)
ap.add_argument("--hid", type=int, default=32)
ap.add_argument("--epochs", type=float, default=3)
ap.add_argument("--batch", type=int, default=2048, help="expansions per step")
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--nll", type=float, default=0.2, help="weight of the sd's Gaussian NLL")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--limit", type=int, default=0, help="expansions per file (0 = all; for smoke tests)")
ap.add_argument("--delta", action="store_true", help="per option also h . (sum of P[f] over the child's features minus "
                "the parent's): what the option changes on the board (the walk has these deltas: nnue8::step_delta)")
ap.add_argument("--ft-from", default=None, help="an nnue8 n8.pt: its feature transformer, frozen (the walk's running "
                "accumulator then feeds the slot head directly)")
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(1)
os.makedirs(args.out, exist_ok=True)
dev = args.device

MAX_ACTIVE, N_SC = 96, 16
ROWB = 2 + 2 * MAX_ACTIVE + 4 * N_SC + 4
ROW = np.dtype([("b", "u1"), ("n", "u1"), ("act", "<u2", (MAX_ACTIVE,)), ("sc", "<f4", (N_SC,)), ("v", "<f4")])
BASE, N_FEAT = 1225, 1225 + 176
NCELL, NSLOT = 50, 40


def scalar_features(sc):
    m = np.clip(np.rint(sc[:, 0:2] * 10), 0, 31).astype(np.int64) + np.array([0, 32])
    r = np.clip(np.rint(sc[:, 2:12]), 0, 7).astype(np.int64) + 64 + 8 * np.arange(10)
    t = np.clip(np.rint(sc[:, 12:13] * 30), 0, 31).astype(np.int64) + 144
    return BASE + np.concatenate([m, r, t], 1)


def load(path):
    """-> per expansion: features [E, 109], stage, cell, position id, option start/count; per option: slot, prior,
    value, bucket."""
    raw = np.fromfile(path[:-4] + ".exp", dtype=np.uint8)
    rows = np.memmap(path, dtype=ROW, mode="r")
    pri = np.memmap(path + ".prior", dtype="<f4", mode="r")
    heads, prow, opts = [], [], []
    o, k = 0, 0
    while o + 4 + ROWB <= len(raw):
        n = int(raw[o]) | (int(raw[o + 1]) << 8)
        if o + 4 + ROWB + n > len(raw):
            break
        heads.append((n, raw[o + 2], raw[o + 3]))
        prow.append(o + 4)
        opts.append(raw[o + 4 + ROWB : o + 4 + ROWB + n])
        o += 4 + ROWB + n
        k += 1
        if args.limit and k >= args.limit:
            break
    h = np.array(heads, dtype=np.int64)
    n = h[:, 0]
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    tot = int(n.sum())
    assert tot <= len(rows) and tot <= len(pri), (path, tot, len(rows), len(pri))
    pr = np.stack([raw[p : p + ROWB] for p in prow]).view(ROW).reshape(-1)
    act = pr["act"].astype(np.int64)
    act = np.where(np.arange(MAX_ACTIVE)[None, :] < pr["n"][:, None], act, N_FEAT)
    feats = np.concatenate([act, scalar_features(pr["sc"])], 1)
    r = np.asarray(rows[:tot])
    # alignment check: every option row carries its expansion's ids (sc[14], sc[15]) = the parent row's
    rid = r["sc"][:, 14:16]
    pid = np.repeat(pr["sc"][:, 14:16], n, axis=0)
    bad = (rid != pid).any(1).mean()
    assert bad < 1e-3, f"{path}: {bad:.4f} of option rows disagree with their expansion's ids"
    cell = np.where(h[:, 2] >= 49, 49, h[:, 2])
    return dict(rows=rows, feats=feats, stage=h[:, 1], cell=cell, pos=pr["sc"][:, 15].astype(np.int64), start=start, n=n,
                slot=np.concatenate(opts).astype(np.int64), prior=np.asarray(pri[:tot], dtype=np.float32),
                v=r["v"].astype(np.float32), b=r["b"].astype(np.int64))


D = [load(p) for p in args.data]
# concatenate files (option indices offset per file); holdout by position id per file
off_o = np.cumsum([0] + [len(d["slot"]) for d in D])
ROWS = [d["rows"] for d in D]


def child_feats(oi):
    """Sorted global option indices -> their child rows' features [n, 109] (as the parents')."""
    k = np.searchsorted(off_o, oi, side="right") - 1
    r = np.concatenate([np.asarray(ROWS[j][oi[k == j] - off_o[j]]) for j in np.unique(k)])
    act = r["act"].astype(np.int64)
    act = np.where(np.arange(MAX_ACTIVE)[None, :] < r["n"][:, None], act, N_FEAT)
    return np.concatenate([act, scalar_features(r["sc"])], 1)

E = {k: np.concatenate([d[k] for d in D]) for k in ("feats", "stage", "cell", "pos", "n")}
E["start"] = np.concatenate([d["start"] + off_o[i] for i, d in enumerate(D)])
O = {k: np.concatenate([d[k] for d in D]) for k in ("slot", "prior", "v", "b")}
assert O["slot"].max() < NSLOT
del D
ho = np.nonzero(E["pos"] % 33 == 0)[0]
tr = np.nonzero(E["pos"] % 33 != 0)[0]
print(f"{len(E['n'])} expansions ({len(tr)} train / {len(ho)} holdout), {len(O['slot'])} options; stages "
      f"{np.bincount(E['stage'], minlength=3).tolist()}; options per expansion {E['n'].mean():.1f}", flush=True)


def batch(ix):
    """Expansions ix -> device tensors: parent features, stage, cell; per option: expansion index (in batch), slot,
    prior, value."""
    ix = np.sort(ix)
    n = E["n"][ix]
    oi = np.concatenate([np.arange(s, s + k) for s, k in zip(E["start"][ix], n)])
    grp = np.repeat(np.arange(len(ix)), n)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev, non_blocking=True)
    cf = t(child_feats(oi)) if args.delta else None
    return (t(E["feats"][ix]), t(E["stage"][ix]), t(E["cell"][ix]), t(grp), t(O["slot"][oi]), t(O["prior"][oi]),
            t(O["v"][oi]), oi, cf)


H, K = args.l1, args.hid


class SlotNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.ft = nn.EmbeddingBag(N_FEAT + 1, H, mode="sum", padding_idx=N_FEAT)
        s.ft_b = nn.Parameter(torch.full((H,), 0.25))
        nn.init.normal_(s.ft.weight, 0, 0.02)
        with torch.no_grad():
            s.ft.weight[N_FEAT] = 0
        s.fc0 = nn.ModuleList([nn.Linear(H // 2, K) for _ in range(3)])
        s.fc1 = nn.ModuleList([nn.Linear(K, K) for _ in range(3)])
        s.emb = nn.Embedding(3 * NCELL * NSLOT, 3 * K)
        nn.init.normal_(s.emb.weight, 0, 0.05)
        s.bias = nn.Embedding(3 * NSLOT, 3)
        nn.init.zeros_(s.bias.weight)
        if args.delta:
            s.pd = nn.EmbeddingBag(N_FEAT + 1, 3 * K, mode="sum", padding_idx=N_FEAT)
            nn.init.zeros_(s.pd.weight)

    def forward(s, x, st, cell, grp, slot, cf=None):
        a = s.ft(x) + s.ft_b
        t = a[:, : H // 2].clamp(0, 1) * a[:, H // 2 :].clamp(0, 1)
        h = torch.zeros(len(x), K, device=x.device)
        for k in range(3):
            m = st == k
            if m.any():
                h[m] = s.fc1[k](s.fc0[k](t[m]).clamp(0, 1)).clamp(0, 1)
        so = st[grp]
        e = s.emb(so * NCELL * NSLOT + cell[grp] * NSLOT + slot)
        if cf is not None:
            # the option's feature delta (shared rows cancel): child features minus the parent's
            e = e + s.pd(cf) - s.pd(x)[grp]
        e = e.view(-1, 3, K)
        out = (e * h[grp].unsqueeze(1)).sum(2) + s.bias(so * NSLOT + slot)
        return out[:, 0], out[:, 1], out[:, 2]  # prior logit, value mean (logit), value log-sd


def group_lse(v, g, ng):
    m = torch.full((ng,), -1e9, device=v.device).scatter_reduce(0, g, v, "amax")
    return m + torch.zeros(ng, device=v.device).index_add(0, g, (v - m[g]).exp()).log()


def losses(net, bt):
    x, st, cell, grp, slot, pri, v, _, cf = bt
    ng = len(x)
    lp, mu, ls = net(x, st, cell, grp, slot, cf)
    q = (pri - group_lse(pri, grp, ng)[grp]).exp()
    kl = (q * (q.clamp_min(1e-12).log() - (lp - group_lse(lp, grp, ng)[grp]))).sum() / ng
    bce = F.binary_cross_entropy_with_logits(mu, v)
    legal = (v > 1e-3) & (v < 1 - 1e-3)
    z = torch.logit(v[legal].clamp(1e-3, 1 - 1e-3))
    lsd = ls[legal].clamp(-5, 3)
    nll = (0.5 * ((z - mu[legal].detach()) / lsd.exp()) ** 2 + lsd).mean()
    return kl, bce, nll, (lp, mu, ls)


net = SlotNet().to(dev)
if args.ft_from:
    sd = torch.load(args.ft_from, map_location="cpu")
    assert sd["ft.weight"].shape == net.ft.weight.shape, (sd["ft.weight"].shape, net.ft.weight.shape)
    with torch.no_grad():
        net.ft.weight.copy_(sd["ft.weight"])
        net.ft_b.copy_(sd["ft_b"])
    net.ft.weight.requires_grad_(False)
    net.ft_b.requires_grad_(False)
    print(f"feature transformer from {args.ft_from} (frozen)", flush=True)
opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=args.lr)
steps = max(1, int(args.epochs * len(tr) / args.batch))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)


def evaluate():
    net.eval()
    agree, kl, ng, ys, ps, regs, cov1, cov2, nleg = 0, 0.0, 0, [], [], [], 0, 0, 0
    with torch.no_grad():
        for i in range(0, len(ho), 8192):
            ix = ho[i : i + 8192]
            bt = batch(ix)
            _, _, _, (lp, mu, ls) = losses(net, bt)
            grp, pri, v = bt[3].cpu().numpy(), bt[5].cpu().numpy(), bt[6].cpu().numpy()
            lp, mu, ls = lp.cpu().numpy(), mu.cpu().numpy(), ls.cpu().numpy()
            p = 1 / (1 + np.exp(-mu))
            ys.append(v)
            ps.append(p)
            st_ = np.concatenate([[0], np.nonzero(np.diff(grp))[0] + 1, [len(grp)]])
            for a0, a1 in zip(st_[:-1], st_[1:]):
                if a1 - a0 < 2:
                    continue
                pe, pp = lp[a0:a1], pri[a0:a1]
                qp = np.exp(pp - pp.max())
                qp /= qp.sum()
                le = pe - pe.max()
                le = le - np.log(np.exp(le).sum())
                kl += float((qp * (np.log(np.maximum(qp, 1e-12)) - le)).sum())
                agree += int(pe.argmax() == pp.argmax())
                regs.append(v[a0:a1].max() - v[a0:a1][mu[a0:a1].argmax()])
                ng += 1
            legal = (v > 1e-3) & (v < 1 - 1e-3)
            z = np.log(np.clip(v, 1e-3, 1 - 1e-3) / (1 - np.clip(v, 1e-3, 1 - 1e-3)))
            d = np.abs(z - mu)[legal] / np.exp(np.clip(ls, -5, 3))[legal]
            cov1 += int((d < 1).sum())
            cov2 += int((d < 2).sum())
            nleg += int(legal.sum())
    net.train()
    y, p = np.concatenate(ys), np.concatenate(ps)
    return (f"holdout corr {np.corrcoef(p, y)[0, 1]:.4f}, mae {np.abs(p - y).mean():.4f} | sibling top-1 regret "
            f"{np.mean(regs):.4f} ({ng} groups) | energy top-1 agree {agree / max(ng, 1):.3f}, KL {kl / max(ng, 1):.3f} | "
            f"sd coverage +-1 {cov1 / max(nleg, 1):.3f} +-2 {cov2 / max(nleg, 1):.3f}")


rng = np.random.default_rng(1)
perm = rng.permutation(tr)
p, t0 = 0, time.time()
for step in range(steps):
    if p + args.batch > len(perm):
        perm, p = rng.permutation(tr), 0
    ix = perm[p : p + args.batch]
    p += args.batch
    kl, bce, nll, _ = losses(net, batch(ix))
    loss = kl + bce + args.nll * nll
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    sched.step()
    with torch.no_grad():
        net.ft.weight.clamp_(-1, 1)
    if step == 0 or (step + 1) % max(1, steps // 10) == 0 or step + 1 == steps:
        print(f"step {step + 1}/{steps} ({time.time() - t0:.0f}s) kl {kl.item():.4f} bce {bce.item():.4f} nll "
              f"{nll.item():.4f} | {evaluate()}", flush=True)
torch.save(net.state_dict(), os.path.join(args.out, "slot.pt"))
# slot.bin (for cheap.rs SlotHead, with --ft-from: the accumulator is the n8.bin's): magic, u32 l1, hid, cells,
# slots; per stage fc0 [hid][l1/2] + bias, fc1 [hid][hid] + bias; emb [3*cells*slots][3*hid]; bias [3*slots][3]
with open(os.path.join(args.out, "slot.bin"), "wb") as f:
    f.write(b"SLOT2\0\0\0" if args.delta else b"SLOT1\0\0\0")
    f.write(struct.pack("<4I", H, K, NCELL, NSLOT))
    w = lambda t: f.write(t.detach().float().cpu().contiguous().numpy().astype("<f4").tobytes())
    for k in range(3):
        w(net.fc0[k].weight); w(net.fc0[k].bias); w(net.fc1[k].weight); w(net.fc1[k].bias)
    w(net.emb.weight); w(net.bias.weight)
    if args.delta:
        w(net.pd.weight[:N_FEAT])  # [N_FEAT][3 * hid]
# parity cases: a few holdout nodes' features, stage, cell, slots and the float outputs
net.eval()
with torch.no_grad():
    ix = ho[:20]
    x, st, cell, grp, slot, _, _, _, cf = batch(ix)
    lp, mu, ls = net(x, st, cell, grp, slot, cf)
    import json
    with open(os.path.join(args.out, "slot_parity.jsonl"), "w") as f:
        for k in range(len(ix)):
            m = (grp == k).cpu().numpy()
            f.write(json.dumps({"feats": [int(v) for v in x[k].cpu().numpy() if v < N_FEAT], "stage": int(st[k]),
                                "cell": int(cell[k]), "slots": slot.cpu().numpy()[m].tolist(),
                                "child_feats": [[int(v) for v in row if v < N_FEAT] for row in cf.cpu().numpy()[m]] if cf is not None else [],
                                "prior": lp.cpu().numpy()[m].round(5).tolist(), "mean": mu.cpu().numpy()[m].round(5).tolist()}) + "\n")
print(f"saved {args.out}/slot.pt; params {sum(q.numel() for q in net.parameters())}", flush=True)
