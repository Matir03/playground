#!/usr/bin/env python3
"""Deep-tree policy distillation into tier 1 and tier 2, measured by sharpening only (user 2026-11-17).

Starts from a lattice net (net.pt + t2.pt, lattice-view) with the trunk frozen and BatchNorm statistics fixed, and
fine-tunes the tier-2 net on deep-search policy targets:

* tier 1 (t1e energy groups: a turn start's searched children and their visits):
  - E, the net's energy head: softmax cross-entropy against the visit shares (--target visits / visits1), as the
    learner's energy loss;
  - C, a "top-centered" energy (an extra head): regression to log(n_i / n_top), so the most visited turn sits at 0;
  - R, a "log-prob" energy (an extra head): regression to log(n_i / N), the turn's share of the root's visits. On
    tier-2 nodes the same head is the prior from the root (below), so on complete turns (sinks) R is tier 2's
    root mass: one head, coherent across both tiers.
* tier 2 (deep/t2b back-filled records, lattice-gen --deep-t2-backfill: a root-lattice node, its kids' tier-1 visits
  below, and the node's share of the root's visits):
  - child priors per node: the prior head's per-cell cross-entropy against the kids' visits below (the learner's
    prior loss);
  - prior from the root per node: R regressed to log(node share).

The extra heads (XHead: C, R) read the tier-2 block features, as the CDF heads do, so the production net and its
export are untouched. Every --eval-every steps, held-out read-outs (games never trained on: --hold) go to
<out>/curve.jsonl: cross-entropy and excess, the predicted distributions' entropy against the targets', mass on the
most visited child, top-1 agreement, the energies' spread, the regressions' errors, and R's calibration (logsumexp of
R over a group, 0 when R is a log-probability over the found turns).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L  # noqa: E402
import minions_steps_learner as _sl  # noqa: E402


class XHead(nn.Module):
    """Two scalar outputs from the tier-2 block features: C (top-centered energy) and R (log root mass)."""

    def __init__(self, ch, cells):
        super().__init__()
        self.net = nn.Sequential(
            # no BatchNorm: its batches alternate between complete turns (t1e) and lattice nodes (t2b), so running
            # statistics would match neither at evaluation (the first run's held-out R error was 36 vs 0.74 in training)
            nn.Conv2d(ch, 8, 1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * cells, 128), nn.ReLU(), nn.Linear(128, 2)
        )

    def forward(self, y):
        return self.net(y)


def load_nets(base, dev):
    with open(os.path.join(base, "meta.json")) as f:
        meta = json.load(f)
    net_p = os.path.join(base, "net.pt")
    t2_p = os.path.join(base, "t2.pt")
    _sl.NORM = meta.get("norm", "bn")
    _sl.GPOOL = L.has_gpool(net_p) or L.has_gpool(t2_p)
    _sl.GPOOL_SE = bool(meta.get("gpool_se")) or L.has_gpool_se(net_p) or L.has_gpool_se(t2_p)
    n_scalars = int(meta.get("n_scalars") or L.n_scalars_of(net_p, default=L.N_SCALARS_S16))
    lv_slots = L.lv_slots_of(t2_p, default=L.LV_SLOTS_V46)
    net1 = L.build_t1(
        meta["t1_arch"],
        hex_planes=bool(meta.get("hex_planes")) or L.has_hex_planes(net_p),
        rich_head=bool(meta.get("t1_rich_head")) or L.has_t1_rich_head(net_p),
        pos_tf=int(meta.get("pos_tf") or L.pos_tf_of(net_p)),
        n_scalars=n_scalars,
    ).to(dev)
    sd = torch.load(net_p, map_location=dev)
    if isinstance(net1, L.PosNet):
        sd = L.pos_from_res(sd, n_scalars=n_scalars)
    L.load_lenient(net1, sd, "tier 1")
    trunk = L.Trunk(net1).to(dev)
    ch, blocks, heads = L.parse_arch(meta["arch"])
    t2 = L.T2Net(
        net1.stem[0].out_channels,
        ch,
        blocks,
        True,
        heads,
        energy_arch=meta.get("energy_arch") or L.energy_arch_of(t2_p),
        vhead_res=bool(meta.get("vhead_res")) or L.has_vhead_res(t2_p),
        kid_move_gather=bool(meta.get("kid_move_gather")) or L.has_kid_move_gather(t2_p),
        kid_adv=bool(meta.get("kid_adv")) or L.has_kid_adv(t2_p),
        n_scalars=n_scalars,
        lv_slots=lv_slots,
    ).to(dev)
    L.load_lenient(
        t2,
        L.translate_t2(
            torch.load(t2_p, map_location=dev),
            True,
            c_trunk=net1.stem[0].out_channels,
            n_scalars=n_scalars,
            lv_slots=lv_slots,
        ),
        "tier 2",
    )
    return trunk, t2, ch, meta


def group_ids(es, g):
    """For energy groups `g`: per child its group (0..len(g)) and its row."""
    cc = es.nkids[g]
    grp = torch.repeat_interleave(torch.arange(len(g), device=g.device), cc)
    first = torch.repeat_interleave(torch.cumsum(cc, 0) - cc, cc)
    rows = es.child[torch.repeat_interleave(es.off[g], cc) + torch.arange(len(grp), device=g.device) - first]
    return grp, rows


def gsum(x, grp, n):
    return torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, grp, x)


def gmax(x, grp, n):
    return torch.full((n,), -1e30, device=x.device, dtype=x.dtype).scatter_reduce(0, grp, x, "amax")


def energy_chunk(trunk, t2, xh, es, g):
    """E, C, R and the targets for the children of groups g (one forward)."""
    with torch.no_grad():
        h, _ = trunk(es.x(es.root[g]))
    grp, rows = group_ids(es, g)
    out = t2(h[grp], es.x(rows))
    e = out[3][:, 1]
    cr = xh(t2.last_y)
    n = len(g)
    tgt = L.energy_targets(es, rows, grp, n)
    v = es.visits[rows].clamp(min=1e-3)
    tot = gsum(v, grp, n)
    lshare = torch.log(v) - torch.log(tot[grp])
    ltop = gmax(lshare, grp, n)
    return e, cr[:, 0], cr[:, 1], tgt, lshare - ltop[grp], lshare, grp, rows, n


def energy_losses(e, c, r, tgt, ctgt, rtgt, grp, n):
    lp = L.group_log_softmax(e, grp, n)
    ce = -(tgt * lp).sum() / n
    hf = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / n
    cnt = gsum(torch.ones_like(c), grp, n).clamp(min=1)
    lc = (gsum((c - ctgt) ** 2, grp, n) / cnt).sum() / n
    lr = (gsum((r - rtgt) ** 2, grp, n) / cnt).sum() / n
    return ce, hf, lc, lr


def t2_prior_and_r(trunk, t2, xh, ds, rshare, idx, t2_base=None, kl_w=0.0, need_r=True):
    """Prior cross-entropy (and target entropy), optional KL anchor to frozen t2_base, and optional R regression."""
    with torch.no_grad():
        rx = L.dense(ds.ract[idx], ds.rn[idx], ds.rscal[idx])
        h, _ = trunk(rx)
    nx = L.dense(ds.nact[idx], ds.nn[idx], ds.nscal[idx])
    logit, _, _, _ = t2(h, nx)
    rec_of, kid = ds.batch(idx)
    flat = ds.kflat[kid].long()
    lg = logit[rec_of, flat]
    group = rec_of * L.CELLS + ds.kcell[kid].long()
    ng = len(idx) * L.CELLS
    lp = L.group_log_softmax(lg, group, ng)
    kn = ds.kn[kid]
    tot = torch.zeros(ng, device=lg.device).index_add_(0, group, kn)
    supp = torch.zeros(ng, device=lg.device).index_add_(0, group, (kn > 0).float())
    cell_ok = (tot > 0) & (supp >= getattr(ds, "min_support", 1))
    tgt = (kn / tot[group].clamp(min=1e-9)) * cell_ok[group]
    n_cells = cell_ok.sum().clamp(min=1)
    l_prior = -(tgt * lp).sum() / n_cells
    h_tgt = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / n_cells
    l_kl = l_prior.new_tensor(0.0)
    if t2_base is not None and kl_w > 0.0:
        with torch.no_grad():
            lg_b, _, _, _ = t2_base(h, nx)
            lp_b = L.group_log_softmax(lg_b[rec_of, flat], group, ng)
            p_b = torch.exp(lp_b) * cell_ok[group]
        l_kl = (p_b * (lp_b - lp)).sum() / n_cells
    if need_r and rshare is not None:
        r = xh(t2.last_y)[:, 1]
        lr = ((r - torch.log(rshare[idx].clamp(min=1e-6))) ** 2).mean()
    else:
        r = l_prior.new_zeros(len(idx))
        lr = l_prior.new_tensor(0.0)
    return l_prior, h_tgt, lr, r, l_kl


def t2_losses(trunk, t2, xh, ds, rshare, idx):
    """Prior cross-entropy (and its targets' entropy) and R's regression to log(root share) on t2b records."""
    lp, ht, lr, r, _ = t2_prior_and_r(trunk, t2, xh, ds, rshare, idx, need_r=True)
    return lp, ht, lr, r


@torch.no_grad()
def sharp(logit, visits, grp, n):
    """Sums over groups: mass on the most visited child, top-1 agreement (ties count), predicted entropy, the logits'
    sd."""
    p = torch.exp(L.group_log_softmax(logit, grp, n))
    vmax = gmax(visits, grp, n)
    top = visits == vmax[grp]
    # the most visited child's mass (first of ties: their mean share is close enough for a read-out)
    ntop = gsum(top.float(), grp, n).clamp(min=1)
    p_top = (gsum(p * top.float(), grp, n) / ntop).sum()
    lmax = gmax(logit, grp, n)
    agree = gsum(((logit == lmax[grp]) & top).float(), grp, n).clamp(max=1).sum()
    ent = -gsum(p * torch.log(p.clamp(min=1e-12)), grp, n).sum()
    cnt = gsum(torch.ones_like(logit), grp, n).clamp(min=2)
    mu = gsum(logit, grp, n) / cnt
    sd = torch.sqrt((gsum((logit - mu[grp]) ** 2, grp, n) / (cnt - 1)).clamp(min=0)).sum()
    return torch.stack([p_top, agree, ent, sd])


@torch.no_grad()
def eval_t2_stages(trunk, t2, ds, idx_all, prefix):
    """Per-stage (Fates/Moves/Spawns) excess CE and top-1 over cells with >= 2 offered kids."""
    out = {}
    st_names = ((0, "fate"), (1, "move"), (2, "spawn"))
    acc = {s: [0.0, 0.0, 0.0] for s, _ in st_names}  # [exc_sum, top1_sum, count]
    for i in range(0, len(idx_all), 2048):
        idx = idx_all[i : i + 2048]
        h, _ = trunk(L.dense(ds.ract[idx], ds.rn[idx], ds.rscal[idx]))
        logit, _, _, _ = t2(h, L.dense(ds.nact[idx], ds.nn[idx], ds.nscal[idx]))
        rec_of, kid = ds.batch(idx)
        lg = logit[rec_of, ds.kflat[kid].long()]
        kn = ds.kn[kid]
        cell = rec_of * L.CELLS + ds.kcell[kid].long()
        ng = len(idx) * L.CELLS
        lp = L.group_log_softmax(lg, cell, ng)
        tsum = torch.zeros(ng, device=lg.device).index_add_(0, cell, kn)
        cnt = torch.zeros(ng, device=lg.device).index_add_(0, cell, torch.ones_like(kn))
        valid = (cnt >= 2) & (tsum > 0)
        if not valid.any():
            continue
        tp = kn / tsum[cell].clamp(min=1e-9)
        ce = torch.zeros(ng, device=lg.device).index_add_(0, cell, -tp * lp)
        ent = torch.zeros(ng, device=lg.device).index_add_(0, cell, -tp * tp.clamp(min=1e-9).log())
        max_t = gmax(tp, cell, ng)
        max_m = gmax(lp, cell, ng)
        hit = ((tp >= max_t[cell] - 1e-7) & (lp >= max_m[cell] - 1e-7)).float()
        hit_g = (torch.zeros(ng, device=lg.device).index_add_(0, cell, hit) > 0).float()
        g_rec = (torch.arange(ng, device=lg.device) // L.CELLS).cpu().numpy()
        g_st = torch.from_numpy(ds.stage[idx.cpu().numpy()][g_rec]).to(lg.device)
        for s, _ in st_names:
            m = valid & (g_st == s)
            if m.any():
                acc[s][0] += float((ce[m] - ent[m]).sum())
                acc[s][1] += float(hit_g[m].sum())
                acc[s][2] += float(m.sum())
    for s, sn in st_names:
        if acc[s][2] > 0:
            out[f"{prefix}_{sn}_exc"] = acc[s][0] / acc[s][2]
            out[f"{prefix}_{sn}_top1"] = acc[s][1] / acc[s][2]
    return out


@torch.no_grad()
def evaluate(trunk, t2, xh, es, ds, rshare, hold_g, hold_r, chunk_kids, nds=None, n_hold_r=None):
    t2.eval()
    xh.eval()
    acc = {}
    def add(k, v, w=1.0):
        a = acc.setdefault(k, [0.0, 0.0])
        a[0] += float(v) * w
        a[1] += w
    if es is not None and len(hold_g):
        for a, b in L.energy_chunks(es.nkids[hold_g], chunk_kids):
            g = hold_g[a:b]
            e, c, r, tgt, ct, rt, grp, rows, n = energy_chunk(trunk, t2, xh, es, g)
            ce, hf, lc, lr = energy_losses(e, c, r, tgt, ct, rt, grp, n)
            add("e_ce", ce, n)
            add("e_excess", ce - hf, n)
            add("t1_target_entropy", hf, n)
            add("c_mse", lc, n)
            add("r_mse", lr, n)
            vis = es.visits[rows]
            for name, lg in (("e", e), ("c", c), ("r", r)):
                s = sharp(lg, vis, grp, n)
                for k, v in zip(("p_top", "top1", "entropy", "sd"), s):
                    add(f"{name}_{k}", v / n, n)
            # R's calibration: logsumexp over the found turns (0 for a log-probability), and C's top at 0
            m = gmax(r, grp, n)
            lse = m + torch.log(gsum(torch.exp(r - m[grp]), grp, n))
            add("r_lse", lse.mean(), n)
            vmax = gmax(vis, grp, n)
            top = vis == vmax[grp]
            add("c_at_top", (gsum(c * top.float(), grp, n) / gsum(top.float(), grp, n).clamp(min=1)).mean(), n)
            # the entropy of the visit-share targets themselves (the C/R heads' implied target distribution)
            sh = vis / gsum(vis, grp, n)[grp]
            add("visit_share_entropy", -gsum(sh * torch.log(sh.clamp(min=1e-12)), grp, n).mean(), n)
    if ds is not None and len(hold_r):
        rs, ts = [], []
        for i in range(0, len(hold_r), 2048):
            idx = hold_r[i : i + 2048]
            lp, ht, lr, r = t2_losses(trunk, t2, xh, ds, rshare, idx)
            add("t2_prior_ce", lp, len(idx))
            add("t2_prior_excess", lp - ht, len(idx))
            add("t2_target_entropy", ht, len(idx))
            add("t2_r_mse", lr, len(idx))
            rs.append(r)
            ts.append(torch.log(rshare[idx].clamp(min=1e-6)))
            # per-cell sharpness of the prior head: (record, cell) groups over the kids with targets
            h, _ = trunk(L.dense(ds.ract[idx], ds.rn[idx], ds.rscal[idx]))
            logit, _, _, _ = t2(h, L.dense(ds.nact[idx], ds.nn[idx], ds.nscal[idx]))
            rec_of, kid = ds.batch(idx)
            lg = logit[rec_of, ds.kflat[kid].long()]
            cell = rec_of * L.CELLS + ds.kcell[kid].long()
            kn = ds.kn[kid]
            tot = torch.zeros(len(idx) * L.CELLS, device=lg.device).index_add_(0, cell, kn)
            # cells with at least two visited kids (a comparison to sharpen on)
            nv = torch.zeros(len(idx) * L.CELLS, device=lg.device).index_add_(0, cell, (kn > 0).float())
            keep = (nv[cell] >= 2) & (tot[cell] > 0)
            if keep.any():
                u, inv = torch.unique(cell[keep], return_inverse=True)
                s = sharp(lg[keep], kn[keep], inv, len(u))
                for k, v in zip(("p_top", "top1", "entropy", "sd"), s):
                    add(f"t2p_{k}", v / len(u), len(u))
                sh = kn[keep] / torch.zeros(len(u), device=lg.device).index_add_(0, inv, kn[keep])[inv]
                add("t2_target_entropy_cells", -torch.zeros(len(u), device=lg.device).index_add_(0, inv, sh * torch.log(sh.clamp(min=1e-12))).mean(), len(u))
                add("t2_visited_kids_per_cell", nv[cell[keep]].float().mean(), len(u))
        r, t = torch.cat(rs), torch.cat(ts)
        add("t2_r_corr", torch.corrcoef(torch.stack([r, t]))[0, 1], 1)
    res = {k: v[0] / max(v[1], 1e-9) for k, v in acc.items()}
    if ds is not None and len(hold_r):
        res.update(eval_t2_stages(trunk, t2, ds, hold_r, "t2b"))
    if nds is not None and n_hold_r is not None and len(n_hold_r):
        res.update(eval_t2_stages(trunk, t2, nds, n_hold_r, "nt2"))
    t2.train()
    xh.train()
    return res


def freeze_bn(*mods):
    for m in mods:
        for x in m.modules():
            if isinstance(x, (nn.BatchNorm1d, nn.BatchNorm2d)):
                x.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="net dir (net.pt, t2.pt, meta.json)")
    ap.add_argument("--train", nargs="+", required=True, help="deep run dirs (their t1e/ and t2b/; e.g. .../deep)")
    ap.add_argument("--hold", nargs="+", required=True, help="held-out deep run dirs (games never trained on)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=24.0, help="passes over the training energy groups")
    ap.add_argument("--groups", type=int, default=64, help="energy groups per step")
    ap.add_argument("--t2-batch", type=int, default=512, help="t2b records per step")
    ap.add_argument("--chunk-kids", type=int, default=2048, help="children per forward (whole groups; a bigger group alone)")
    ap.add_argument("--target", default="visits", choices=["visits", "visits1"], help="E's targets (C and R always use visit shares)")
    ap.add_argument("--min-group-visits", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--xh-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--w-e", type=float, default=1.0)
    ap.add_argument("--w-c", type=float, default=0.1)
    ap.add_argument("--w-r", type=float, default=0.1)
    ap.add_argument("--w-prior", type=float, default=1.0)
    ap.add_argument("--w-rnode", type=float, default=0.1)
    ap.add_argument("--no-t2", action="store_true", help="tier-1 targets only (no t2b records)")
    ap.add_argument("--no-t1", action="store_true", help="tier-2 targets only (no energy groups)")
    ap.add_argument("--min-cell-support", type=int, default=1, help="t2b/t2 prior loss only on cells with >= this many visited kids")
    ap.add_argument("--stage-balance", action="store_true", help="sample t2b training records uniformly across stages 0/1/2 (Fates/Moves/Spawns)")
    ap.add_argument("--normal-t2", nargs="+", default=None, help="optional normal self-play data dirs (sub='t2') mixed into prior training")
    ap.add_argument("--normal-t2-hold", nargs="+", default=None, help="optional normal self-play data dirs (sub='t2') for held-out per-stage eval")
    ap.add_argument("--normal-t2-frac", type=float, default=0.5, help="weight of normal t2 prior loss relative to deep t2b when --normal-t2 is set")
    ap.add_argument("--kl-base", type=float, default=0.0, help="KL(p_base || p_model) anchor weight on t2 prior cells")
    ap.add_argument("--blocks-lr-scale", type=float, default=1.0, help="LR multiplier for t2 inp+blocks (0 freezes them, <1 slows drift)")
    ap.add_argument("--steps", type=int, default=0, help="override total optimizer steps (0 = compute from --epochs)")
    ap.add_argument("--evals", type=int, default=12, help="held-out read-outs over the run (and one before)")
    ap.add_argument("--seed", type=int, default=1117)
    ap.add_argument("--init", help="start from a distill run's t2.pt + xhead.pt (e.g. to read it out on other held-out data)")
    ap.add_argument("--eval-only", action="store_true", help="one held-out read-out (of --init or the base), no training")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    trunk, t2, ch, meta = load_nets(args.base, dev)
    xh = XHead(ch, L.CELLS).to(dev)
    for p in trunk.parameters():
        p.requires_grad_(False)
    trunk.eval()
    # Freeze t2 BatchNorm stats BEFORE any forward pass (including bias init below!),
    # otherwise complete-turn energy chunks corrupt t2's running_mean/running_var.
    t2.eval()
    freeze_bn(t2)
    t2_base = None
    if args.kl_base > 0.0:
        _, t2_base, _, _ = load_nets(args.base, dev)
        for p in t2_base.parameters():
            p.requires_grad_(False)
        t2_base.eval()
    L.ENERGY_TARGET.update(kind=args.target)
    t0 = time.time()

    def energy_set(dirs):
        recs = L.root_groups(L.load_energy(dirs), args.min_group_visits)
        return recs
    es = es_h = None
    if not args.no_t1:
        rt, rh = energy_set(args.train), energy_set(args.hold)
        nt = int((rt["kind"] == 0).sum())
        es = L.ESet(np.concatenate([rt, rh]), dev)
        tr_g = torch.arange(nt, device=dev)
        ho_g = torch.arange(nt, es.n, device=dev)
        print(f"energy: {nt} train groups, {es.n - nt} held-out, {len(es.child) / max(es.n, 1):.0f} children/group", flush=True)
    else:
        tr_g = ho_g = torch.zeros(0, dtype=torch.long, device=dev)
    ds = None
    tr_r = ho_r = torch.zeros(0, dtype=torch.long, device=dev)
    tr_by_stage = None
    rshare = None
    if not args.no_t2:
        rt, kt = L.load_t2(args.train, sub="t2b")
        rh, kh = L.load_t2(args.hold, sub="t2b")
        if len(rt) == 0:
            sys.exit("no t2b records in --train (lattice-gen --deep-t2-backfill)")
        ds = L.T2Set(np.concatenate([rt, rh]), np.concatenate([kt, kh]), dev, False, t2.slots)
        ds.min_support = args.min_cell_support
        rshare = torch.from_numpy(np.concatenate([rt["n"], rh["n"]]).astype(np.float32)).to(dev)
        assert float(rshare.max()) <= 1.0 + 1e-4, "t2b record n is not a root share (not a --deep-t2-backfill run?)"
        tr_r = torch.arange(len(rt), device=dev)
        ho_r = torch.arange(len(rt), len(rt) + len(rh), device=dev)
        if args.stage_balance:
            st_tr = rt["stage"]
            tr_by_stage = [torch.from_numpy(np.where(st_tr == s)[0]).to(dev) for s in (0, 1, 2)]
            tr_by_stage = [x for x in tr_by_stage if len(x) > 0]
        print(f"t2b: {len(rt)} train records ({len(kt)} kids), {len(rh)} held-out; root share median {float(np.median(rt['n'])):.4f}; min_support={args.min_cell_support} stage_bal={args.stage_balance}", flush=True)
    nds_tr = nds_ho = None
    ntr_r = nho_r = torch.zeros(0, dtype=torch.long, device=dev)
    if args.normal_t2:
        nrt, nkt = L.load_t2(args.normal_t2, sub="t2")
        nds_tr = L.T2Set(nrt, nkt, dev, False, t2.slots)
        nds_tr.min_support = max(args.min_cell_support, 2)
        ntr_r = torch.arange(len(nrt), device=dev)
        print(f"normal_t2 train: {len(nrt)} records ({len(nkt)} kids), min_support={nds_tr.min_support}", flush=True)
    if args.normal_t2_hold:
        nrh, nkh = L.load_t2(args.normal_t2_hold, sub="t2")
        nds_ho = L.T2Set(nrh, nkh, dev, False, t2.slots)
        nho_r = torch.arange(len(nrh), device=dev)
        print(f"normal_t2 hold: {len(nrh)} records ({len(nkh)} kids)", flush=True)
    # R starts at the mean log share, C at the mean log ratio to the top (a fresh head's first steps otherwise only
    # chase the offset)
    with torch.no_grad():
        if es is not None:
            g = tr_g[: min(len(tr_g), 16)]
            cs, rs = [], []
            for a, b in L.energy_chunks(es.nkids[g], args.chunk_kids):
                _, _, _, _, ct, rt_, _, _, _ = energy_chunk(trunk, t2, xh, es, g[a:b])
                cs.append(ct)
                rs.append(rt_)
            xh.net[-1].bias.copy_(torch.tensor([torch.cat(cs).mean().item(), torch.cat(rs).mean().item()], device=dev))
    if args.init:
        # after the bias init above, so a loaded head keeps its own
        t2.load_state_dict(torch.load(os.path.join(args.init, "t2.pt"), map_location=dev))
        xh.load_state_dict(torch.load(os.path.join(args.init, "xhead.pt"), map_location=dev))
    print(f"load {time.time() - t0:.0f}s", flush=True)
    head_params, body_params = [], []
    for name, p in t2.named_parameters():
        if name.startswith("kid.") or name.startswith("ehead."):
            head_params.append(p)
        else:
            if args.blocks_lr_scale <= 0.0:
                p.requires_grad_(False)
            else:
                body_params.append(p)
    param_groups = [{"params": head_params, "lr": args.lr}]
    max_lrs = [args.lr]
    if body_params:
        param_groups.append({"params": body_params, "lr": args.lr * args.blocks_lr_scale})
        max_lrs.append(args.lr * args.blocks_lr_scale)
    if args.w_c > 0.0 or args.w_r > 0.0 or args.w_rnode > 0.0:
        param_groups.append({"params": list(xh.parameters()), "lr": args.xh_lr})
        max_lrs.append(args.xh_lr)
    opt = torch.optim.AdamW(param_groups, weight_decay=args.wd)
    if args.steps > 0:
        n_steps = args.steps
    else:
        n_steps = max(int(args.epochs * max(len(tr_g), 1) / args.groups), 1) if es is not None else max(int(args.epochs * len(tr_r) / args.t2_batch), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=n_steps, pct_start=0.05)
    t2.train()
    xh.train()
    freeze_bn(t2)
    curve = open(os.path.join(args.out, "curve.jsonl"), "a")
    def log_eval(step):
        r = evaluate(trunk, t2, xh, es, ds, rshare, ho_g, ho_r, args.chunk_kids, nds=nds_ho, n_hold_r=nho_r)
        freeze_bn(t2)
        r |= {"step": step, "epoch": step * args.groups / max(len(tr_g), 1) if es is not None else step * args.t2_batch / max(len(tr_r), 1),
              "secs": round(time.time() - t0)}
        curve.write(json.dumps(r) + "\n")
        curve.flush()
        keys = (
            "epoch", "e_excess", "e_p_top", "e_top1", "e_entropy", "t1_target_entropy",
            "c_mse", "r_mse", "r_lse", "t2_prior_excess", "t2p_p_top", "t2p_top1", "t2p_entropy",
            "t2b_fate_exc", "t2b_fate_top1", "t2b_move_exc", "t2b_move_top1", "t2b_spawn_exc", "t2b_spawn_top1",
            "nt2_fate_exc", "nt2_fate_top1", "nt2_move_exc", "nt2_move_top1", "nt2_spawn_exc", "nt2_spawn_top1",
            "t2_r_mse", "t2_r_corr",
        )
        print("eval " + " ".join(f"{k} {r[k]:.4f}" for k in keys if k in r), flush=True)
    log_eval(0)
    if args.eval_only:
        print(f"done ({time.time() - t0:.0f}s)", flush=True)
        return
    every = max(n_steps // args.evals, 1)
    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        msg = {}
        if es is not None:
            g = tr_g[torch.randint(len(tr_g), (args.groups,), device=dev)]
            for a, b in L.energy_chunks(es.nkids[g], args.chunk_kids):
                e, c, r, tgt, ct, rt_, grp, rows, n = energy_chunk(trunk, t2, xh, es, g[a:b])
                ce, hf, lc, lr = energy_losses(e, c, r, tgt, ct, rt_, grp, n)
                # chunk losses are per-group means over the chunk: weight by its share of the step's groups
                w = n / len(g)
                (w * (args.w_e * ce + args.w_c * lc + args.w_r * lr)).backward()
                for k, v in (("e", ce - hf), ("c", lc), ("r", lr)):
                    msg[k] = msg.get(k, 0.0) + w * v.item()
        if ds is not None:
            if tr_by_stage is not None:
                per = max(args.t2_batch // len(tr_by_stage), 1)
                idx = torch.cat([s[torch.randint(len(s), (per,), device=dev)] for s in tr_by_stage])
            else:
                idx = tr_r[torch.randint(len(tr_r), (args.t2_batch,), device=dev)]
            need_r = args.w_rnode > 0.0
            lp, ht, lr, _, lkl = t2_prior_and_r(trunk, t2, xh, ds, rshare, idx, t2_base=t2_base, kl_w=args.kl_base, need_r=need_r)
            w_deep = (1.0 - args.normal_t2_frac) if nds_tr is not None else 1.0
            loss_d = args.w_prior * w_deep * lp + (args.w_rnode * lr if need_r else 0.0) + args.kl_base * w_deep * lkl
            loss_d.backward()
            msg["prior"] = (lp - ht).item()
            if need_r:
                msg["rnode"] = lr.item()
            if args.kl_base > 0.0:
                msg["kl"] = lkl.item()
        if nds_tr is not None:
            nidx = ntr_r[torch.randint(len(ntr_r), (args.t2_batch,), device=dev)]
            nlp, nht, _, _, nlkl = t2_prior_and_r(trunk, t2, xh, nds_tr, None, nidx, t2_base=t2_base, kl_w=args.kl_base, need_r=False)
            w_norm = args.normal_t2_frac
            (args.w_prior * w_norm * nlp + args.kl_base * w_norm * nlkl).backward()
            msg["nprior"] = (nlp - nht).item()
        opt.step()
        sched.step()
        if step % max(n_steps // 50, 1) == 0:
            print(f"step {step}/{n_steps} " + " ".join(f"{k} {v:.4f}" for k, v in msg.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
        if (step + 1) % every == 0 or step == n_steps - 1:
            log_eval(step + 1)
            torch.save(t2.state_dict(), os.path.join(args.out, "t2.pt"))
            torch.save(xh.state_dict(), os.path.join(args.out, "xhead.pt"))
    json.dump(vars(args) | {"steps": n_steps, "meta": meta}, open(os.path.join(args.out, "run.json"), "w"), indent=1)
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
