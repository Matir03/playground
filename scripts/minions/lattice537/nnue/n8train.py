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
Trunk conditioning (--trunk, 2026-10-31, the user's design: the NNUE replaces the tier-2 net on top of the trunk): rows
with ids (sc[13] = 1, sc[15] = position, sc[14] = expansion) and a `<rows>.trunk` side file (per position: u32 position,
u32 length, f16 trunk image, 96 x 49) get a float head's projection of their root's trunk image added to the
accumulator (1x1 conv 96 -> 32, ReLU, linear to L1); at play time it runs once per tier-1 node and only the commits are
updated incrementally. Exported as n8head.bin. --split-pos: hold out whole positions (pos % 33 == 0). --rank W: a
listwise loss within sibling groups (one expansion's children; complete turns of one root), batches of whole groups.
Usage: n8train.py --rows a.bin b.bin --out DIR [--l1 1024] [--epochs 8] [--trunk] [--split-pos] [--rank 0.5]"""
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
ap.add_argument("--trunk", action="store_true")
ap.add_argument("--split-pos", action="store_true")
ap.add_argument("--split-mod", type=int, default=33)
ap.add_argument("--rank", type=float, default=0.0)
ap.add_argument("--joint", default=None, help="tier-1 net.pt: fine-tune its trunk jointly (implies --trunk; images computed live "
                "from each position's row, BN frozen)")
ap.add_argument("--joint-lr", type=float, default=0.1, help="the trunk's learning rate as a share of --lr")
ap.add_argument("--rank-t", type=float, default=0.25, help="listwise temperature in logit units")
ap.add_argument("--ids-only", action="store_true", help="only rows with position ids (the control for --trunk)")
ap.add_argument("--window", type=int, default=0,
                help="group batches: split the groups (file order) into this many windows and shuffle within --window-mix "
                     "random windows at a time, so the memory-mapped working set fits in the page cache (0: global shuffle)")
ap.add_argument("--window-mix", type=int, default=4)
ap.add_argument("--energy", type=float, default=0.0,
                help="energy stacks 4..7 (2026-10-31): listwise KL to the teacher's tier-2 prior (<rows>.prior) per expansion")
args = ap.parse_args()
if args.joint:
    args.trunk = True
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


class Rows:
    """The rows files memory-mapped (all of them in RAM at once, then concatenated, was ~24 GB at 45M rows):
    whole columns on demand, rows gathered per batch."""

    def __init__(s, parts, keep=None):
        """keep: per part, the sorted indices of its rows in use (None: all). Filtering by index arrays keeps the
        files memory-mapped -- boolean-indexing a memmap copies every kept row into RAM (27 GB at ~75M rows)."""
        s.parts = parts
        s.keep = keep if keep is not None else [None] * len(parts)
        s.off = np.cumsum([0] + [len(x) if k is None else len(k) for x, k in zip(parts, s.keep)])

    def __len__(s):
        return int(s.off[-1])

    def col(s, name, c=None):
        out = []
        for x, k in zip(s.parts, s.keep):
            v = np.asarray(x[name] if c is None else x[name][:, c])
            out.append(v if k is None else v[k])
        return np.concatenate(out)

    def take(s, idx):
        """Rows at sorted global indices."""
        k = np.searchsorted(s.off, idx, side="right") - 1
        out = []
        for j in np.unique(k):
            loc = idx[k == j] - s.off[j]
            out.append(s.parts[j][loc if s.keep[j] is None else s.keep[j][loc]])
        return np.concatenate(out)

    def select(s, mask):
        keep = []
        for j, x in enumerate(s.parts):
            m = np.nonzero(mask[s.off[j] : s.off[j + 1]])[0]
            keep.append(m if s.keep[j] is None else s.keep[j][m])
        return Rows(s.parts, keep)


parts = [np.memmap(p, dtype=ROW, mode="r") for p in args.rows]
pris = None
if args.energy:
    # rows with a prior logit only (the sidecar may be shorter than the rows after a kill)
    pris = []
    for k, p in enumerate(args.rows):
        pp = np.memmap(p + ".prior", dtype="<f4", mode="r") if os.path.exists(p + ".prior") else np.zeros(0, "<f4")
        n = min(len(pp), len(parts[k]))
        parts[k] = parts[k][:n]
        pris.append(np.asarray(pp[:n]))
if args.trunk or args.ids_only or args.split_pos or args.rank or args.energy:
    masks = [np.asarray(x["sc"][:, 13]) == 1 for x in parts]
    keep = [np.nonzero(m)[0] for m in masks]
    if pris is not None:
        pris = [x[k] for x, k in zip(pris, keep)]
else:
    keep = None
pri = np.concatenate(pris) if pris is not None else None
rows = Rows(parts, keep)
fid = np.concatenate([np.full(int(rows.off[k + 1] - rows.off[k]), k, np.int64) for k in range(len(parts))])
pos_id = rows.col("sc", 15).astype(np.int64)
exp_id = rows.col("sc", 14).astype(np.int64)
TR_C, TR_CELLS = 96, 49
trunks, tidx = None, None
if args.trunk:
    keys, imgs = [], []
    for k, p in enumerate(args.rows):
        if not os.path.exists(p + ".trunk"):
            continue  # its rows have no trunk images: dropped below
        b = open(p + ".trunk", "rb").read()
        o = 0
        while o + 8 <= len(b):
            i, n = struct.unpack_from("<II", b, o)
            assert n == TR_C * TR_CELLS, n
            keys.append(k * (1 << 32) + i)
            imgs.append(np.frombuffer(b, "<f2", n, o + 8))
            o += 8 + 2 * n
    keys = np.array(keys)
    order = np.argsort(keys)
    keys = keys[order]
    trunks = torch.from_numpy(np.stack([imgs[j] for j in order]).astype(np.float32)).view(-1, TR_C, TR_CELLS)
    rk = fid * (1 << 32) + pos_id
    tidx = np.searchsorted(keys, rk)
    if args.joint:  # the trunk images come live from the trunk: any position with rows qualifies
        tidx = np.zeros(len(rk), np.int64)
        keys = np.unique(rk)
        tidx = np.searchsorted(keys, rk)
    ok = (tidx < len(keys)) & (keys[np.minimum(tidx, len(keys) - 1)] == rk)
    print(f"trunks for {len(keys)} positions; rows with a trunk {ok.mean():.4f}", flush=True)
    if not ok.all():  # (a second in-RAM copy of every row: 13.6 GB at 52M rows; OOM-killed m6te 2026-11-01)
        rows, fid, pos_id, exp_id, tidx = rows.select(ok), fid[ok], pos_id[ok], exp_id[ok], tidx[ok]
        if pri is not None:
            pri = pri[ok]
trunk_net, jact, jsc = None, None, None
if args.joint:
    # 2026-11-01 (user: can the trunk improve fitting?): each position's trunk input = node_features of any of its
    # rows restricted to the position channels (trunk_check.py: corr 0.99998 with the stored images)
    sys.path.insert(0, "python")
    import minions_lattice_learner as LL, minions_steps_learner as SL
    rk = fid * (1 << 32) + pos_id
    ukeys, first = np.unique(rk, return_index=True)
    tidx = np.searchsorted(ukeys, rk)
    order = np.argsort(first)
    r0s = rows.take(first[order])
    r0 = np.empty_like(r0s)
    r0[order] = r0s
    ja = r0["act"].astype(np.int64)
    ja = np.where(np.arange(MAX_ACTIVE)[None, :] < r0["n"][:, None], ja, SL.SPARSE_DIM)
    js = r0["sc"].astype(np.float32).copy()
    js[:, 13:] = 0
    jact, jsc = torch.from_numpy(ja).to(args.device), torch.from_numpy(js).to(args.device)
    n1 = LL.build_t1("pos:96x8")
    LL.load_lenient(n1, LL.pos_from_res(torch.load(args.joint, map_location="cpu")), "tier 1")
    trunk_net = LL.Trunk(n1).to(args.device).eval()  # BN stays frozen (running stats), weights train
    print(f"joint trunk: {len(ukeys)} positions, {sum(p.numel() for p in trunk_net.parameters())} params, lr x{args.joint_lr}", flush=True)


def trunk_images(j):
    """Live trunk images [n, 96, 49] for position indices j (one trunk call per distinct position)."""
    jt = torch.from_numpy(j).to(args.device)
    u, inv = torch.unique(jt, return_inverse=True)
    h, _ = trunk_net(LL.dense_x(jact[u], jsc[u]))
    return h.reshape(len(u), TR_C, TR_CELLS)[inv]


rb, rv = rows.col("b"), rows.col("v")
print(f"{len(rows)} rows; buckets {np.bincount(rb, minlength=4).tolist()}; value mean {rv.mean():.3f}, "
      f"zeros (illegal) {(rv == 0).mean():.3f}", flush=True)
del rv
dev = args.device
if args.split_pos:
    ho = np.nonzero(pos_id % args.split_mod == 0)[0]
else:
    counts = np.bincount(fid, minlength=len(parts))
    off = np.cumsum(np.concatenate([[0], counts]))
    ho = np.concatenate([np.arange(off[k + 1] - int(counts[k] * args.holdout), off[k + 1]) for k in range(len(parts))])
tr = np.setdiff1d(np.arange(len(rows)), ho)
nho = len(ho)
# sibling groups (--rank): one expansion's children; a complete turn's group is its root (all its complete turns)
gkey = (fid * (1 << 24) + pos_id) * (1 << 25) + np.where(rb == 3, (1 << 25) - 1, exp_id)
# one expansion's rows (the energy's softmax group; complete turns included)
ekey = (fid * (1 << 24) + pos_id) * (1 << 25) + exp_id
bkey = ekey if args.energy else gkey
if args.rank or args.energy:
    o = tr[np.argsort(bkey[tr], kind="stable")]
    cut = np.nonzero(np.diff(bkey[o]))[0] + 1
    groups = np.split(o, cut)
    groups = [g for g in groups if len(g) >= 2]
    print(f"{len(groups)} training groups of >= 2 rows (mean {np.mean([len(g) for g in groups]):.1f})", flush=True)


def batch(idx):
    """Rows idx -> (features [n, 109] long, bucket, value) on the device, built per batch (all at once would be ~17 GB)."""
    idx = np.sort(idx)
    r = rows.take(idx)
    act = r["act"].astype(np.int64)
    act = np.where(np.arange(MAX_ACTIVE)[None, :] < r["n"][:, None], act, N_FEAT)
    f = np.concatenate([act, scalar_features(r["sc"])], 1)
    t = lambda a: torch.from_numpy(a).to(dev, non_blocking=True)
    if args.joint:
        tr_ = trunk_images(tidx[idx])
    else:
        tr_ = trunks[torch.from_numpy(tidx[idx])].to(dev, non_blocking=True) if args.trunk else None
    pr = t(pri[idx].astype(np.float32)) if pri is not None else None
    return t(f), t(r["b"].astype(np.int64)), t(r["v"].astype(np.float32)), tr_, gkey[idx], pr, ekey[idx]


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
        ns = 8 if args.energy else 4
        s.fc0 = nn.ModuleList([nn.Linear(H // 2, 16) for _ in range(ns)])
        s.fc1 = nn.ModuleList([nn.Linear(30, 32) for _ in range(ns)])
        s.fc2 = nn.ModuleList([nn.Linear(32, 1) for _ in range(ns)])
        if args.trunk:
            s.h1 = nn.Conv1d(TR_C, 32, 1)
            s.h2 = nn.Linear(32 * TR_CELLS, H)
            nn.init.zeros_(s.h2.weight)
            nn.init.zeros_(s.h2.bias)

    def head(s, tr):
        return s.h2(F.relu(s.h1(tr)).flatten(1))

    def forward(s, x, b, tr=None, energy=False):
        """Value logits (stacks 0..3 by bucket); with energy=True also the energies (stacks 4..7)."""
        a = s.ft(x) + s.ft_b
        if tr is not None:
            a = a + s.head(tr)
        t = a[:, : H // 2].clamp(0, 1) * a[:, H // 2 :].clamp(0, 1)
        outs = []
        for base in (0, 4) if energy else (0,):
            out = torch.zeros(len(x), device=x.device)
            for k in range(4):
                m = b == k
                if not m.any():
                    continue
                j = base + k
                y0 = s.fc0[j](t[m])
                c = y0[:, :15].clamp(0, 1)
                h = torch.cat([c * c * (127 / 128), c], 1)
                y1 = s.fc1[j](h).clamp(0, 1)
                out[m] = s.fc2[j](y1).squeeze(1) + y0[:, 15]
            outs.append(out)
        return (outs[0], outs[1]) if energy else outs[0]

    def clip(s):
        with torch.no_grad():
            # int16 at 255 = 1.0: <= 109 active rows of |w| <= 1 plus the bias stay inside +-32767
            s.ft.weight.clamp_(-1, 1)
            s.ft_b.clamp_(-1, 1)
            for k in range(len(s.fc0)):
                for l in (s.fc0[k], s.fc1[k], s.fc2[k]):
                    l.weight.clamp_(-WMAX, WMAX)


net = Net().to(dev)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
if args.joint:
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": args.lr},
                            {"params": trunk_net.parameters(), "lr": args.lr * args.joint_lr}])
steps = int(args.epochs * len(tr) / args.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps, pct_start=0.05)


def evaluate():
    net.eval()
    os_, ys, bs, es, ps = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, nho, 65536):
            x, b, y, trk, _, pr, _ = batch(ho[i : i + 65536])
            if args.energy:
                o_, e_ = net(x, b, trk, energy=True)
                es.append(e_.cpu())
                ps.append(pr.cpu())
            else:
                o_ = net(x, b, trk)
            os_.append(o_)
            ys.append(y)
            bs.append(b)
    net.train()
    o, y, bb = torch.cat(os_).cpu(), torch.cat(ys).cpu(), torch.cat(bs).cpu()
    bce = F.binary_cross_entropy_with_logits(o, y).item()
    yc = y.clamp(1e-6, 1 - 1e-6)
    ent = -(yc * yc.log() + (1 - yc) * (1 - yc).log()).mean().item()
    p = torch.sigmoid(o)
    corr = np.corrcoef(p.numpy(), y.numpy())[0, 1]
    # ranking on holdout sibling groups: does the top-valued (by the net) sibling have the top target?
    gk = gkey[np.sort(ho)][: len(o)]
    gi = np.unique(gk, return_inverse=True)[1]
    on, yn, b3 = o.numpy(), y.numpy(), bb.numpy() == 3
    srt = np.lexsort((-on, gi))
    g2, y2, t2_ = gi[srt], yn[srt], b3[srt]
    st_ = np.concatenate([[0], np.nonzero(np.diff(g2))[0] + 1])
    size = np.diff(np.concatenate([st_, [len(g2)]]))
    reg = (np.maximum.reduceat(y2, st_) - y2[st_])[size >= 2]
    t3 = t2_[st_][size >= 2]
    rk = f" | sibling top-1 regret {reg.mean():.4f} (complete turns {reg[t3].mean() if t3.any() else float('nan'):.4f}; {len(reg)} groups)"
    en = ""
    if args.energy:
        # energy vs the teacher's prior per holdout expansion: top-1 agreement, KL
        e_, p_ = torch.cat(es).numpy(), torch.cat(ps).numpy()
        ek = ekey[np.sort(ho)][: len(e_)]
        srt = np.argsort(ek, kind="stable")
        ek, e_, p_ = ek[srt], e_[srt], p_[srt]
        st_ = np.concatenate([[0], np.nonzero(np.diff(ek))[0] + 1, [len(ek)]])
        agree, kl, ng = 0, 0.0, 0
        for a0, a1 in zip(st_[:-1], st_[1:]):
            if a1 - a0 < 2:
                continue
            pe, pp = e_[a0:a1], p_[a0:a1]
            qp = np.exp(pp - pp.max()); qp /= qp.sum()
            le = pe - pe.max(); le = le - np.log(np.exp(le).sum())
            kl += float((qp * (np.log(np.maximum(qp, 1e-12)) - le)).sum())
            agree += int(pe.argmax() == pp.argmax())
            ng += 1
        en = f" | energy top-1 agree {agree / max(ng, 1):.3f}, KL {kl / max(ng, 1):.3f} ({ng} groups)"
    by = " ".join(f"b{k} mae {(p[bb == k] - y[bb == k]).abs().mean().item():.3f}" for k in range(4) if (bb == k).any())
    ill = y == 0
    il = f" | illegal rows: mean p {p[ill].mean().item():.3f}" if ill.any() else ""
    return f"holdout bce excess {bce - ent:.4f}, corr {corr:.4f}, mae {(p - y).abs().mean().item():.4f} | {by}{il}{rk}{en}"


t0 = time.time()
p = 0
rng = np.random.default_rng(1)
ptr = rng.permutation(tr)
def rank_loss(o, y, g):
    """Listwise: per sibling group, KL(softmax(logit(y)/T) || softmax(o/T))."""
    g = torch.from_numpy(np.unique(g, return_inverse=True)[1]).to(dev)
    ng = int(g.max()) + 1
    T = args.rank_t
    yl = torch.logit(y.clamp(0.01, 0.99)) / T
    ol = o / T
    def lse(v):
        m = torch.full((ng,), -1e9, device=dev).scatter_reduce(0, g, v, "amax")
        return m + torch.zeros(ng, device=dev).index_add(0, g, (v - m[g]).exp()).log()
    q = (yl - lse(yl)[g]).exp()
    lp = ol - lse(ol)[g]
    return -(q * lp).sum() / ng + (q * (q.clamp_min(1e-12)).log()).sum() / ng


def kl_loss(o, tgt, g):
    """Per group: KL(softmax(tgt) || softmax(o)), mean over groups."""
    g = torch.from_numpy(np.unique(g, return_inverse=True)[1]).to(dev)
    ng = int(g.max()) + 1

    def lse(v):
        m = torch.full((ng,), -1e9, device=dev).scatter_reduce(0, g, v, "amax")
        return m + torch.zeros(ng, device=dev).index_add(0, g, (v - m[g]).exp()).log()

    q = (tgt - lse(tgt)[g]).exp()
    lp = o - lse(o)[g]
    return (q * ((q.clamp_min(1e-12)).log() - lp)).sum() / ng


def group_order():
    """An epoch's group order: global shuffle, or windowed (see --window)."""
    if not args.window:
        return rng.permutation(len(groups))
    win = np.array_split(np.arange(len(groups)), args.window)
    wo = rng.permutation(args.window)
    return np.concatenate([rng.permutation(np.concatenate([win[j] for j in wo[i : i + args.window_mix]]))
                           for i in range(0, args.window, args.window_mix)])


gp = 0
gperm = group_order() if (args.rank or args.energy) else None
for step in range(steps):
    if args.rank or args.energy:
        # whole groups up to the batch size
        idx, n = [], 0
        while n < args.batch:
            if gp >= len(gperm):
                gperm, gp = group_order(), 0
            gg = groups[gperm[gp]]
            gp += 1
            idx.append(gg)
            n += len(gg)
        idx = np.concatenate(idx)
    else:
        if p + args.batch > len(ptr):
            ptr, p = rng.permutation(tr), 0
        idx = ptr[p : p + args.batch]
        p += args.batch
    x, b, y, trk, gk, pr, ek = batch(idx)
    if args.energy:
        o, e = net(x, b, trk, energy=True)
    else:
        o = net(x, b, trk)
    loss = F.binary_cross_entropy_with_logits(o, y)
    if args.energy:
        loss = loss + args.energy * kl_loss(e, pr, ek)
    if args.rank:
        loss = loss + args.rank * rank_loss(o, y, gk)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    net.clip()
    if (step + 1) % max(steps // 10, 1) == 0 or step + 1 == steps:
        print(f"step {step + 1}/{steps} ({time.time() - t0:.0f}s) loss {loss.item():.4f} | {evaluate()}", flush=True)
torch.save(net.state_dict(), os.path.join(args.out, "n8.pt"))
if args.joint:
    torch.save(trunk_net.net.state_dict(), os.path.join(args.out, "trunk.pt"))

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
    fh.write(b"N8NN" + struct.pack("<3I", H, N_FEAT, len(net.fc0)))
    fh.write(q16(sd["ft.weight"][:N_FEAT]).tobytes())
    fh.write(q16(sd["ft_b"]).tobytes())
    for k in range(len(net.fc0)):
        fh.write(blocked(sd[f"fc0.{k}.weight"], H // 2).tobytes())
        fh.write(qb(sd[f"fc0.{k}.bias"]).tobytes())
        fh.write(blocked(sd[f"fc1.{k}.weight"], 32).tobytes())
        fh.write(qb(sd[f"fc1.{k}.bias"]).tobytes())
        fh.write(q8(sd[f"fc2.{k}.weight"].reshape(-1)).tobytes())
        fh.write(qb(sd[f"fc2.{k}.bias"]).tobytes())
# parity cases: float model outputs on holdout rows (the Rust integer net should be close, not equal)
with open(os.path.join(args.out, "parity.jsonl"), "w") as fh, torch.no_grad():
    net.eval()
    x, b, y, trk, _, _, _ = batch(ho[:300])
    if args.energy:
        o, e = net(x, b, trk, energy=True)
        o, e = o.cpu(), e.cpu()
    else:
        o, e = net(x, b, trk).cpu(), None
    for k in range(len(o)):
        f = [int(v) for v in x[k].tolist() if v != N_FEAT]
        c = {"feats": f, "bucket": int(b[k]), "logit": float(o[k]), "target": float(y[k])}
        if trk is not None and k < 50:
            c["trunk"] = [round(float(v), 4) for v in trk[k].flatten().tolist()]
        fh.write(json.dumps(c) + "\n")
        if e is not None and k < 100:
            # the energy stack (4 + bucket); compared like a value (sigmoid), which is fine for parity
            c = dict(c, bucket=int(b[k]) + 4, logit=float(e[k]))
            fh.write(json.dumps(c) + "\n")
if args.trunk:
    # n8head.bin: magic N8TH, u32 c_in, cells, c_mid, l1; f32 h1_w [c_mid][c_in], h1_b [c_mid], h2_w [l1][c_mid * cells]
    # (flattened channel-major: c * cells + cell), h2_b [l1]; its output is added (x 255, rounded) to the accumulator
    with open(os.path.join(args.out, "n8head.bin"), "wb") as fh:
        fh.write(b"N8TH" + struct.pack("<4I", TR_C, TR_CELLS, 32, H))
        for k in ("h1.weight", "h1.bias", "h2.weight", "h2.bias"):
            fh.write(sd[k].astype("<f4").reshape(-1).tobytes())
json.dump({"l1": H, "n_feat": N_FEAT, "rows": len(rows), "final": evaluate()}, open(os.path.join(args.out, "meta.json"), "w"))
print("exported", os.path.join(args.out, "n8.bin"))
