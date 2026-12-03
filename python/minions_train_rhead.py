#!/usr/bin/env python3
"""Train ONLY `t2.ehead` to predict inner-node log root-mass `R(u) = log(node_visits / root_visits)`
on deep-search `t2b` records (stage-balanced across Fates / Moves / Spawns), with trunk and all other
`t2` weights (`inp`, `blocks`, `kid`, `vconv`, `vfc`) and their BatchNorm stats 100% FROZEN.

Exports a single-tower `tier2.onnx` (zero extra inference cost, bit-for-bit identical `logit`/`value`/`v2`
to `--base`) where the `"energy"` output carries `R(u)` for Tier-2 joint-synergy selection (`t1x t2rs=W`).
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L  # noqa: E402
import minions_policy_distill as D  # noqa: E402

assert L.SPARSE_PLANES == 26 and L.POS_PLANES == 14, (
    f"minions_train_rhead.py expects SPARSE_PLANES=26, POS_PLANES=14; got ({L.SPARSE_PLANES}, {L.POS_PLANES})"
)


class SingleTowerTier2Export(nn.Module):
    def __init__(self, t2):
        super().__init__()
        self.t2 = t2

    def forward(self, hs, hidx, nidx, nscal, kid):
        h = hs.index_select(0, hidx.long()).float()
        x = L.dense_x(nidx, nscal)
        logit, vlog, v2, extra = self.t2(h, x)
        k = kid.long()
        out = (
            logit.reshape(-1).gather(0, k),
            torch.sigmoid(vlog.reshape(-1).gather(0, k)),
            torch.sigmoid(v2),
        )
        if self.t2.lview:
            out = out + (extra[:, 1],)
        return out


@torch.no_grad()
def eval_r(trunk, t2, ds, rshare, idx_all, batch=2048):
    t2.eval()
    preds, tgts, stages = [], [], []
    for i in range(0, len(idx_all), batch):
        idx = idx_all[i : i + batch]
        h, _ = trunk(L.dense(ds.ract[idx], ds.rn[idx], ds.rscal[idx]))
        _, _, _, extra = t2(h, L.dense(ds.nact[idx], ds.nn[idx], ds.nscal[idx]))
        preds.append(extra[:, 1])
        tgts.append(torch.log(rshare[idx].clamp(min=1e-6)))
        stages.append(torch.from_numpy(ds.stage[idx.cpu().numpy()]).to(idx.device))
    p = torch.cat(preds)
    t = torch.cat(tgts)
    st = torch.cat(stages)
    res = {
        "r_mse": float(((p - t) ** 2).mean()),
        "r_mae": float((p - t).abs().mean()),
        "r_corr": float(torch.corrcoef(torch.stack([p, t]))[0, 1]),
        "r_mean": float(p.mean()),
        "t_mean": float(t.mean()),
        "r_sd": float(p.std()),
        "t_sd": float(t.std()),
    }
    for s, name in ((0, "fate"), (1, "move"), (2, "spawn")):
        m = st == s
        if m.sum() >= 10:
            ps, ts = p[m], t[m]
            res[f"{name}_mse"] = float(((ps - ts) ** 2).mean())
            res[f"{name}_corr"] = float(torch.corrcoef(torch.stack([ps, ts]))[0, 1])
    return res


def export_net(base_dir, trunk, t2, out_dir):
    meta_path = os.path.join(base_dir, "meta.json")
    base_meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    base_sp = int(base_meta.get("sparse_planes", L.LEGACY_SPARSE_PLANES))
    assert base_sp == L.SPARSE_PLANES, (
        f"base_dir {base_dir} has sparse_planes={base_sp} != {L.SPARSE_PLANES}; "
        f"upgrade base with add_water_plane.py before copying tier1.onnx alongside a 26-plane tier2.onnx"
    )
    os.makedirs(out_dir, exist_ok=True)
    for fn in ["tier1.onnx", "value.onnx", "value_sparse.onnx", "lattice.json", "meta.json", "cdf.bin", "net.pt"]:
        src = os.path.join(base_dir, fn)
        dst = os.path.join(out_dir, fn)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
    for dn in ["tier1.trt_cache", "tier1_cg.trt_cache", "value_sparse.trt_cache"]:
        src = os.path.abspath(os.path.join(base_dir, dn))
        dst = os.path.join(out_dir, dn)
        if os.path.isdir(src) and not os.path.exists(dst):
            os.symlink(src, dst)
    t2_cpu = t2.to("cpu").eval()
    torch.save(t2_cpu.state_dict(), os.path.join(out_dir, "t2.pt"))
    b, k = 64, 24
    c = trunk.net.stem[0].out_channels
    pad = torch.full((b, L.MAX_ACTIVE), L.SPARSE_DIM, dtype=torch.int32)
    sc = torch.zeros(b, L.N_SCALARS)
    mod = SingleTowerTier2Export(t2_cpu).eval()
    out_onnx = os.path.join(out_dir, "tier2.onnx")
    torch.onnx.export(
        mod,
        (
            torch.zeros(8, c, L.N, L.N, dtype=torch.float16),
            torch.zeros(b, dtype=torch.int32),
            pad,
            sc,
            torch.zeros(b * k, dtype=torch.int32),
        ),
        out_onnx,
        input_names=["hs", "hidx", "nidx", "nscal", "kid"],
        output_names=["logit", "value", "v2"] + (["energy"] if t2_cpu.lview else []),
        dynamic_axes={
            "hs": {0: "u"},
            "hidx": {0: "b"},
            "nidx": {0: "b"},
            "nscal": {0: "b"},
            "kid": {0: "t"},
            "logit": {0: "t"},
            "value": {0: "t"},
            "v2": {0: "b"},
            **({"energy": {0: "b"}} if t2_cpu.lview else {}),
        },
        opset_version=17,
        dynamo=False,
    )
    print(f"exported single-tower R-head net to {out_dir} ({os.path.getsize(out_onnx) / 1e6:.2f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--hold", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output net directory (t2.pt + tier2.onnx + curve.jsonl)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trunk, t2, ch, meta = D.load_nets(args.base, dev)
    trunk.eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    t2.eval()
    for p in t2.parameters():
        p.requires_grad_(False)
    for p in t2.ehead.parameters():
        p.requires_grad_(True)

    rt, kt = L.load_t2(args.train, sub="t2b")
    rh, kh = L.load_t2(args.hold, sub="t2b")
    ds = L.T2Set(np.concatenate([rt, rh]), np.concatenate([kt, kh]), dev, False, t2.slots)
    rshare = torch.from_numpy(np.concatenate([rt["n"], rh["n"]]).astype(np.float32)).to(dev)
    tr_by_stage = [torch.from_numpy(np.where(rt["stage"] == s)[0]).to(dev) for s in (0, 1, 2)]
    tr_by_stage = [x for x in tr_by_stage if len(x) > 0]
    ho_r = torch.arange(len(rt), len(rt) + len(rh), device=dev)
    print(
        f"R-head train: {len(rt)} train ({[len(x) for x in tr_by_stage]} F/M/S), {len(rh)} hold; "
        f"target log-share mean={float(torch.log(rshare[:len(rt)].clamp(min=1e-6)).mean()):.3f}",
        flush=True,
    )

    # Initialize final linear bias of ehead to target mean log-share for clean step-0 convergence.
    with torch.no_grad():
        mean_log = float(torch.log(rshare[: len(rt)].clamp(min=1e-6)).mean())
        t2.ehead[-1].bias.fill_(mean_log)

    os.makedirs(args.out, exist_ok=True)
    curve_path = os.path.join(args.out, "curve.jsonl")
    opt = torch.optim.AdamW(t2.ehead.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.05)

    def log_eval(step):
        ev = eval_r(trunk, t2, ds, rshare, ho_r)
        ev["step"] = step
        with open(curve_path, "a") as f:
            f.write(json.dumps(ev) + "\n")
        print(
            f"step {step:4d}: mse={ev['r_mse']:.4f} corr={ev['r_corr']:.4f} "
            f"(F {ev.get('fate_corr',0):.3f}/{ev.get('fate_mse',0):.3f} "
            f"M {ev.get('move_corr',0):.3f}/{ev.get('move_mse',0):.3f} "
            f"S {ev.get('spawn_corr',0):.3f}/{ev.get('spawn_mse',0):.3f})",
            flush=True,
        )

    t0 = time.time()
    log_eval(0)
    per_st = max(1, args.batch // len(tr_by_stage))
    for step in range(1, args.steps + 1):
        # Keep everything except ehead strictly in eval() (frozen BN); ehead trains cleanly on inner t2b nodes.
        t2.eval()
        t2.ehead.train()
        idx = torch.cat([pool[torch.randint(0, len(pool), (per_st,), device=dev)] for pool in tr_by_stage])
        with torch.no_grad():
            h, _ = trunk(L.dense(ds.ract[idx], ds.rn[idx], ds.rscal[idx]))
            nx = L.dense(ds.nact[idx], ds.nn[idx], ds.nscal[idx])
            y = t2.blocks(t2.inp(torch.cat([h, L.planes_of(nx)], 1)))
        pred = t2.ehead(y).squeeze(-1)
        tgt = torch.log(rshare[idx].clamp(min=1e-6))
        loss = ((pred - tgt) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            log_eval(step)

    print(f"trained {args.steps} steps in {time.time() - t0:.1f}s", flush=True)
    export_net(args.base, trunk, t2, args.out)


if __name__ == "__main__":
    main()
