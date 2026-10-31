"""NNUE-size tier 2 (2026-10-30, user: a CPU NNUE as tier 2 that outputs only the top value below each child, priors
derived from those values -- the value prior t2vp tau 0.02-0.03 already matched the learned prior head in play, 0.484).

Model: the node's lattice view (sparse active features of the 24 lview planes + 13 scalars) summed into an accumulator
of width H; each kid (cell, slot) adds its own learned H-vector -- the incremental NNUE update of committing that
choice -- then clipped ReLU -> 32 -> 32 -> 1 gives the kid's value logit (the best value below it, for the mover). The
node value reads the accumulator alone through its own 32 -> 1. No trunk image: the node view already holds the position.
Trained on tier-2 search records (kid q where set: max-backup values) by BCE; CPU (torch threads).

Test (records never trained on, another chain's data): kid value BCE and its excess over the targets' entropy; priors
derived as per-cell softmax(v / tau) scored against the visit-share targets (CE and its excess = the learner's
prior_excess), and top-1 agreement with the most visited kid; the same for gen1365 (learned prior head and its own
kid values through the same softmax).
Usage: t2nnue.py --train DIRS.. --test DIR --out OUT [--hidden 256] [--epochs 8]"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/matir/playground/python")
import minions_lattice_learner as L

ap = argparse.ArgumentParser()
ap.add_argument("--train", nargs="+", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--l1", type=int, default=32)
ap.add_argument("--epochs", type=float, default=8)
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--teacher", default="data/models/minions/lattice537/nets/gen1365")
ap.add_argument("--kid-unit", action="store_true", help="kid vectors per (cell, slot, unit on the cell): the exact delta of a move depends on the mover's type")
ap.add_argument("--distill", type=float, default=0.0, help="weight of gen1365's kid values (every kid) as extra BCE targets; labels cached in OUT/../teacher_labels.pt")
ap.add_argument("--trunk", action="store_true", help="also read gen1365's tier-1 trunk image of the turn start (computed once per turn by the GPU in play): pooled into the accumulator, and its vector at the kid's cell into the kid head")
ap.add_argument("--tfeat", action="store_true", help="(user 2026-10-30) embedding tables generated per turn from the trunk image: feature (plane, cell) adds W[plane] T[:, cell]; a kid adds Q[kind] T[:, cell] (+ Qd T[:, dest] for moves) -- per-turn precomputable, so node/kid updates stay accumulator adds")
ap.add_argument("--taus", default="0.01,0.02,0.03,0.05")
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(1)
os.makedirs(args.out, exist_ok=True)
dev = "cpu"
SL = L.LV_SLOTS
NFEAT = L.SPARSE_DIM + 1  # + padding index
NSC = L.N_SCALARS


class Nnue(nn.Module):
    def __init__(s, H, l1):
        super().__init__()
        s.feat = nn.EmbeddingBag(NFEAT, H, mode="sum", padding_idx=L.SPARSE_DIM)
        s.scal = nn.Linear(NSC, H)
        s.kid = nn.Embedding(L.CELLS * SL * (13 if args.kid_unit else 1), H)
        TC = 96 if args.trunk else 0
        if args.tfeat:
            s.wp = nn.Parameter(torch.randn(L.SPARSE_DIM // L.CELLS, H, 96) * 0.01)
            s.qk = nn.Parameter(torch.randn(3, H, 96) * 0.01)
            s.qd = nn.Parameter(torch.randn(H, 96) * 0.01)
        if args.trunk:
            s.tpool = nn.Linear(TC, H)
        s.k1, s.k2, s.k3 = nn.Linear(H + TC, l1), nn.Linear(l1, l1), nn.Linear(l1, 1)
        s.n1, s.n2 = nn.Linear(H, l1), nn.Linear(l1, 1)
        nn.init.normal_(s.feat.weight, 0, 0.05)
        nn.init.normal_(s.kid.weight, 0, 0.05)

    def acc(s, act, cnt, scal):
        slots = torch.arange(L.MAX_ACTIVE)[None, :]
        a = act.long().masked_fill(slots >= cnt[:, None].long(), L.SPARSE_DIM)
        return s.feat(a) + s.scal(scal)

    def forward(s, act, cnt, scal, rec_of, flat, troot=None, kcell=None):
        a = s.acc(act, cnt, scal)
        if args.tfeat:
            T = TRUNK[troot].float().transpose(1, 2)  # [B, 49, 96]
            B, A = act.shape
            act_ = act.long()
            valid = torch.arange(A)[None, :] < cnt[:, None].long()
            bi = torch.arange(B)[:, None].expand(B, A)[valid]
            f = act_[valid]
            tv = T[bi, f % L.CELLS]  # [n, 96]
            pl = f // L.CELLS
            add = torch.zeros(len(f), a.shape[1])
            for p_ in pl.unique().tolist():
                m = pl == p_
                add[m] = tv[m] @ s.wp[p_].T
            a = a + torch.zeros_like(a).index_add(0, bi, add)
            slot = (flat // 13 if args.kid_unit else flat) % SL
            kind = (slot >= L.LV_MOVE_OFF).long() + (slot >= L.LV_SPAWN_OFF).long()
            to = T[rec_of, kcell]  # [K, 96]
            kv_add = torch.zeros(len(flat), a.shape[1])
            for k_ in range(3):
                m = kind == k_
                if m.any():
                    kv_add[m] = to[m] @ s.qk[k_].T
            mv = kind == 1
            if mv.any():
                dest = MOVE_DEST[kcell[mv], slot[mv] - L.LV_MOVE_OFF]
                ok = dest >= 0
                td = torch.zeros(int(mv.sum()), 96)
                td[ok] = T[rec_of[mv][ok], dest[ok]]
                kv_add[mv] = kv_add[mv] + td @ s.qd.T
            c = torch.clamp(a[rec_of] + s.kid(flat) + kv_add, 0, 1)
            kv = s.k3(F.relu(s.k2(F.relu(s.k1(c))))).squeeze(1)
            nv = s.n2(F.relu(s.n1(torch.clamp(a, 0, 1)))).squeeze(1)
            return kv, nv
        if args.trunk:
            T = TRUNK[troot].float()  # [B, 96, 49]
            a = a + s.tpool(T.mean(2))
        c = torch.clamp(a[rec_of] + s.kid(flat), 0, 1)
        if args.trunk:
            c = torch.cat([c, T[rec_of, :, kcell]], 1)
        kv = s.k3(F.relu(s.k2(F.relu(s.k1(c))))).squeeze(1)
        nv = s.n2(F.relu(s.n1(torch.clamp(a, 0, 1)))).squeeze(1)
        return kv, nv


def load(dirs):
    r, k = L.load_t2(dirs, sub="t2")
    ds = L.T2Set(r, k, dev, False, SL)
    if args.kid_unit:
        # unit code (0 none, 1..12 by plane) on each record's cells, from its active features
        act = r["nact"].astype(np.int64)
        valid = np.arange(L.MAX_ACTIVE)[None, :] < r["nn"][:, None]
        units = np.zeros((len(r), L.CELLS), np.int64)
        isu = valid & (act < 12 * L.CELLS)
        ri, ci = np.nonzero(isu)
        units[ri, act[ri, ci] % L.CELLS] = act[ri, ci] // L.CELLS + 1
        rec = np.repeat(np.arange(len(r)), r["kids"].astype(np.int64))
        ku = units[rec, k["cell"].astype(np.int64)]
        ds.kflat = torch.from_numpy((k["cell"].astype(np.int64) * SL + k["slot"].astype(np.int64)) * 13 + ku)
    return ds, r


def scal(ds, idx):
    return ds.nscal[idx][:, :NSC]


def cell_targets(ds, idx, rec_of, kid):
    group = rec_of * L.CELLS + ds.kcell[kid].long()
    ng = len(idx) * L.CELLS
    kn = ds.kn[kid]
    tot = torch.zeros(ng).index_add_(0, group, kn)
    supp = torch.zeros(ng).index_add_(0, group, (kn > 0).float())
    ok = (tot > 0) & (supp >= 2)  # cells comparing at least two visited choices
    tgt = kn / tot[group].clamp(min=1e-9) * ok[group]
    return group, ng, tgt, ok


def prior_metrics(lp, group, ng, tgt, ok, kn):
    n = ok.sum().clamp(min=1)
    ce = -(tgt * lp).sum() / n
    h = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / n
    # top-1: the kid with the highest prior is the most visited one
    gm = torch.full((ng,), -1e9).scatter_reduce(0, group, lp, "amax")
    vm = torch.full((ng,), -1.0).scatter_reduce(0, group, kn, "amax")
    hit = torch.zeros(ng).index_add_(0, group, ((lp >= gm[group]) & (kn >= vm[group])).float())
    return ce.item(), h.item(), ((hit > 0) & ok).float().sum().item(), ok.sum().item()


t0 = time.time()
tr, trr = load(args.train)
te, ter = load([args.test])
print(f"train {tr.n} records ({int(tr.nkids.sum())} kids, value targets on {tr.kqok_frac:.3f}); test {te.n}; load {time.time() - t0:.0f}s", flush=True)

net = Nnue(args.hidden, args.l1)
npar = sum(p.numel() for p in net.parameters())
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
steps = int(args.epochs * tr.n / args.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
taus = [float(x) for x in args.taus.split(",")]


def evaluate(fn):
    """fn(idx, rec_of, kid) -> (kid value logits, node value logits, learned prior logits or None)."""
    agg = {}
    with torch.no_grad():
        for i in range(0, te.n, 4096):
            idx = torch.arange(i, min(i + 4096, te.n))
            rec_of, kid = te.batch(idx)
            kv, nv, pl = fn(idx, rec_of, kid)
            km, qm = te.kqok[kid], te.qok[idx]
            y = te.kq[kid].clamp(1e-6, 1 - 1e-6)
            bce = F.binary_cross_entropy_with_logits(kv[km], y[km], reduction="sum").item()
            ent = -(y * y.log() + (1 - y) * (1 - y).log())[km].sum().item()
            yn = te.q[idx].clamp(1e-6, 1 - 1e-6)
            nb = F.binary_cross_entropy_with_logits(nv[qm], yn[qm], reduction="sum").item()
            group, ng, tgt, ok = cell_targets(te, idx, rec_of, kid)
            d = {"kid_bce": (bce, km.sum().item()), "kid_bce_excess": (bce - ent, km.sum().item()), "node_bce": (nb, qm.sum().item())}
            v = torch.sigmoid(kv)
            for t in taus:
                ce, h, hit, n = prior_metrics(L.group_log_softmax(v / t, group, ng), group, ng, tgt, ok, te.kn[kid])
                d[f"vprior{t}_excess"] = ((ce - h) * n, n)
                d[f"vprior{t}_top1"] = (hit, n)
            if pl is not None:
                ce, h, hit, n = prior_metrics(L.group_log_softmax(pl, group, ng), group, ng, tgt, ok, te.kn[kid])
                d["learned_prior_excess"] = ((ce - h) * n, n)
                d["learned_prior_top1"] = (hit, n)
            for k_, (a, n) in d.items():
                s = agg.setdefault(k_, [0.0, 0.0])
                s[0] += a
                s[1] += n
    return {k_: a / max(n, 1) for k_, (a, n) in agg.items()}


res = {}
tpath = os.path.join(args.teacher, "net.pt")
if os.path.exists(tpath):
    # gen1365 on the same test records (CPU)
    import minions_steps_learner as _sl
    _sl.NORM = L.norm_of(tpath)
    net1 = L.build_t1("pos:96x8")
    L.load_lenient(net1, L.pos_from_res(torch.load(tpath, map_location=dev)) if isinstance(net1, L.PosNet) else torch.load(tpath, map_location=dev), "tier 1")
    trunk = L.Trunk(net1).eval()
    ch, blocks, heads = L.parse_arch("96x6")
    t2 = L.T2Net(net1.stem[0].out_channels, ch, blocks, True, heads)
    L.load_lenient(t2, L.translate_t2(torch.load(os.path.join(args.teacher, "t2.pt"), map_location=dev), True), "tier 2")
    t2.eval()

    def teacher(idx, rec_of, kid, ds=None):
        ds = te if ds is None else ds
        h, _ = trunk(L.dense(ds.ract[idx], ds.rn[idx], ds.rscal[idx]))
        logit, vlog, v, _ = t2(h, L.dense(ds.nact[idx], ds.nn[idx], ds.nscal[idx]))
        flat = (ds.kflat[kid].long() // 13) if args.kid_unit else ds.kflat[kid].long()
        return vlog[rec_of, flat], v, logit[rec_of, flat]

    t1 = time.time()
    res["gen1365"] = evaluate(teacher)
    print(f"gen1365 ({time.time() - t1:.0f}s): " + " ".join(f"{k} {v:.4f}" for k, v in res["gen1365"].items()), flush=True)


# turn.rs build_offsets / build_move_dest (7x7, x = c % 7, y = c // 7); -1 off-board
_off = [(0, 0)] + [(dx, dy) for dy in range(-3, 4) for dx in range(-3, 4) if max(abs(dx), abs(dy), abs(dx + dy)) <= 3 and (dx, dy) != (0, 0)]
assert len(_off) == 37
MOVE_DEST = torch.full((L.CELLS, 37), -1, dtype=torch.long)
for c_ in range(L.CELLS):
    for k_, (dx, dy) in enumerate(_off):
        nx, ny = c_ % 7 + dx, c_ // 7 + dy
        if 0 <= nx < 7 and 0 <= ny < 7:
            MOVE_DEST[c_, k_] = ny * 7 + nx
TRUNK = None
if args.trunk or args.tfeat:
    # one trunk image per distinct turn start (train and test together), fp16 [U, 96, 49]
    key = lambda r: np.concatenate([np.ascontiguousarray(r["ract"]).view(np.uint8).reshape(len(r), -1),
                                    np.ascontiguousarray(r["rscal"]).view(np.uint8).reshape(len(r), -1)], 1)
    kk = np.concatenate([key(trr), key(ter)])
    uk, first, inv = np.unique(kk, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    tr.troot, te.troot = torch.from_numpy(inv[: tr.n]), torch.from_numpy(inv[tr.n :])
    src = np.concatenate([np.arange(tr.n), np.arange(te.n)])[first]
    isd = first >= tr.n
    TRUNK = torch.empty(len(uk), 96, 49, dtype=torch.float16)
    t1 = time.time()
    with torch.no_grad():
        for i in range(0, len(uk), 2048):
            sl = slice(i, min(i + 2048, len(uk)))
            rows, dsel = torch.from_numpy(src[sl]), isd[sl]
            for ds_, m in ((tr, ~dsel), (te, dsel)):
                if m.any():
                    j = rows[torch.from_numpy(m)]
                    h, _ = trunk(L.dense(ds_.ract[j], ds_.rn[j], ds_.rscal[j]))
                    TRUNK[torch.arange(sl.start, sl.stop)[torch.from_numpy(m)]] = h.reshape(len(j), 96, 49).half()
    print(f"trunk images: {len(uk)} turn starts ({time.time() - t1:.0f}s)", flush=True)


def student(idx, rec_of, kid):
    kv, nv = net(te.nact[idx], te.nn[idx], scal(te, idx), rec_of, te.kflat[kid].long(),
                 te.troot[idx] if (args.trunk or args.tfeat) else None, te.kcell[kid].long())
    return kv, nv, None


tkv = None
if args.distill > 0:
    # gen1365's kid value logits on every training kid (CPU, cached: ~15 min for 630k records)
    cache = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"teacher_labels_{tr.n}.pt")
    if os.path.exists(cache):
        tkv = torch.load(cache)
    else:
        tkv = torch.empty(int(tr.nkids.sum()))
        t1 = time.time()
        with torch.no_grad():
            for i in range(0, tr.n, 4096):
                idx = torch.arange(i, min(i + 4096, tr.n))
                rec_of, kid = tr.batch(idx)
                tkv[kid] = teacher(idx, rec_of, kid, tr)[0]
                if i % (4096 * 20) == 0:
                    print(f"  labels {i}/{tr.n} ({time.time() - t1:.0f}s)", flush=True)
        torch.save(tkv, cache)
    print(f"distill: gen1365 kid values, weight {args.distill}", flush=True)
print(f"NNUE H {args.hidden} l1 {args.l1}: {npar} params, {steps} steps", flush=True)
perm = torch.randperm(tr.n)
p = 0
t1 = time.time()
for step in range(steps):
    if p + args.batch > tr.n:
        perm, p = torch.randperm(tr.n), 0
    idx = perm[p : p + args.batch]
    p += args.batch
    rec_of, kid = tr.batch(idx)
    kv, nv = net(tr.nact[idx], tr.nn[idx], scal(tr, idx), rec_of, tr.kflat[kid].long(),
                 tr.troot[idx] if (args.trunk or args.tfeat) else None, tr.kcell[kid].long())
    km, qm = tr.kqok[kid], tr.qok[idx]
    loss = L.masked_bce(kv, tr.kq[kid], km) + 0.5 * L.masked_bce(nv, tr.q[idx], qm)
    if tkv is not None:
        loss = loss + args.distill * F.binary_cross_entropy_with_logits(kv, torch.sigmoid(tkv[kid]))
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if (step + 1) % max(steps // 8, 1) == 0 or step + 1 == steps:
        net.eval()
        m = evaluate(student)
        net.train()
        print(f"step {step + 1}/{steps} ({time.time() - t1:.0f}s) loss {loss.item():.4f} | " + " ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
res["nnue"] = m
res["nnue_params"] = npar
torch.save(net.state_dict(), os.path.join(args.out, "nnue.pt"))
json.dump(res, open(os.path.join(args.out, "result.json"), "w"), indent=1)
print("done")
