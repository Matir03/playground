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
    meta = json.load(open(os.path.join(base, "meta.json")))
    _sl.NORM = meta.get("norm", "bn")
    _sl.GPOOL = L.has_gpool(os.path.join(base, "net.pt")) or L.has_gpool(os.path.join(base, "t2.pt"))
    net1 = L.build_t1(meta["t1_arch"]).to(dev)
    sd = torch.load(os.path.join(base, "net.pt"), map_location=dev)
    if isinstance(net1, L.PosNet):
        sd = L.pos_from_res(sd)
    L.load_lenient(net1, sd, "tier 1")
    trunk = L.Trunk(net1).to(dev)
    ch, blocks, heads = L.parse_arch(meta["arch"])
    t2 = L.T2Net(net1.stem[0].out_channels, ch, blocks, True, heads).to(dev)
    L.load_lenient(t2, L.translate_t2(torch.load(os.path.join(base, "t2.pt"), map_location=dev), True), "tier 2")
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


def t2_losses(trunk, t2, xh, ds, rshare, idx):
    """Prior cross-entropy (and its targets' entropy) and R's regression to log(root share) on t2b records."""
    lp, _, _, ht = L.losses(trunk, t2, ds, idx)
    r = xh(t2.last_y)[:, 1]
    lr = ((r - torch.log(rshare[idx].clamp(min=1e-6))) ** 2).mean()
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
def evaluate(trunk, t2, xh, es, ds, rshare, hold_g, hold_r, chunk_kids):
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
    t2.train()
    xh.train()
    return {k: v[0] / max(v[1], 1e-9) for k, v in acc.items()}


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
    rshare = None
    if not args.no_t2:
        rt, kt = L.load_t2(args.train, sub="t2b")
        rh, kh = L.load_t2(args.hold, sub="t2b")
        if len(rt) == 0:
            sys.exit("no t2b records in --train (lattice-gen --deep-t2-backfill)")
        ds = L.T2Set(np.concatenate([rt, rh]), np.concatenate([kt, kh]), dev, False, t2.slots)
        rshare = torch.from_numpy(np.concatenate([rt["n"], rh["n"]]).astype(np.float32)).to(dev)
        assert float(rshare.max()) <= 1.0 + 1e-4, "t2b record n is not a root share (not a --deep-t2-backfill run?)"
        tr_r = torch.arange(len(rt), device=dev)
        ho_r = torch.arange(len(rt), len(rt) + len(rh), device=dev)
        print(f"t2b: {len(rt)} train records ({len(kt)} kids), {len(rh)} held-out; root share median {float(np.median(rt['n'])):.4f}", flush=True)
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
    params_t2 = [p for p in t2.parameters()]
    opt = torch.optim.AdamW([{"params": params_t2, "lr": args.lr}, {"params": list(xh.parameters()), "lr": args.xh_lr}], weight_decay=args.wd)
    n_steps = max(int(args.epochs * max(len(tr_g), 1) / args.groups), 1) if es is not None else max(int(args.epochs * len(tr_r) / args.t2_batch), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.xh_lr], total_steps=n_steps, pct_start=0.05)
    t2.train()
    xh.train()
    freeze_bn(t2)
    curve = open(os.path.join(args.out, "curve.jsonl"), "a")
    def log_eval(step):
        r = evaluate(trunk, t2, xh, es, ds, rshare, ho_g, ho_r, args.chunk_kids)
        freeze_bn(t2)
        r |= {"step": step, "epoch": step * args.groups / max(len(tr_g), 1) if es is not None else step * args.t2_batch / max(len(tr_r), 1),
              "secs": round(time.time() - t0)}
        curve.write(json.dumps(r) + "\n")
        curve.flush()
        keys = ("epoch", "e_excess", "e_p_top", "e_top1", "e_entropy", "t1_target_entropy", "c_mse", "r_mse", "r_lse", "t2_prior_excess", "t2p_p_top", "t2p_top1", "t2p_entropy", "t2_target_entropy_cells", "t2_r_mse", "t2_r_corr")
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
            idx = tr_r[torch.randint(len(tr_r), (args.t2_batch,), device=dev)]
            lp, ht, lr, _ = t2_losses(trunk, t2, xh, ds, rshare, idx)
            (args.w_prior * lp + args.w_rnode * lr).backward()
            msg["prior"], msg["rnode"] = (lp - ht).item(), lr.item()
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
