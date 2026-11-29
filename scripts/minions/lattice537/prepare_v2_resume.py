#!/usr/bin/env python3
"""Prepare a 100% function-preserving warm-start seed checkpoint for lattice537 V2.

Starting from an existing V1 lattice checkpoint (e.g. nets/gen1356 or nets/gen1365):
  1. Optionally seeds tier-2 from --t2-init or blends head-only prior logits from
     --t2-prior-from (e.g. policy/pdistill/t2clean_head/t2.pt) without touching values.
  2. Enables global pooling bias (--gpool, zero-initialized on every ResBlock).
  3. Zeroes the untouched V1 dead input columns activated by lview_v2:
       - t2.pt inp.0.weight: plane 24 (c_trunk + 24) and scalars 3, 6, 8, 11, 13, 14, 15
         (c_trunk + 25 + k)
       - net.pt (PosNet) stem.0.weight: scalars 3, 6, 8, 11 (POS_PLANES + k = 13 + k ->
         indices [16, 19, 21, 24])
     and verifies 0.0000 max abs diff between V1 inputs and V2-perturbed inputs at step 0.
  4. Warm-fits the 8-block trunk's own value head (`net1.head`) for `--t1-trunk`
     (~40% faster tier-1 inference) with frozen trunk & t2 to match t2's root value
     (`sv[:, 0]`, optionally blended with t1 search targets via --t1-target-blend),
     re-calibrates `net1.head.bn` exact population stats (ready for --freeze-bn), and
     reports held-out MAE and R^2.
  5. Exports `net.pt`, `t2.pt`, `tier1.onnx` (`--t1-trunk`), `tier2.onnx`,
     `value.onnx`, `value_sparse.onnx`, `lattice.json`, and `meta.json` with
     `"lview_v2": true`, `"t1_trunk": true`, `"gpool": true`, copying any auxiliary
     CDF/rank checkpoints from `--src`.

CPU self-test & dry-run modes (safe while GPU is busy):
  CUDA_VISIBLE_DEVICES="" python/.venv/bin/python scripts/minions/lattice537/prepare_v2_resume.py --self-test
  CUDA_VISIBLE_DEVICES="" python/.venv/bin/python scripts/minions/lattice537/prepare_v2_resume.py \
      --src data/models/minions/lattice537/nets/gen1356 \
      --data data/models/minions/lattice537/data/gen1356 \
      --dry-run --max-records 512 --head-epochs 5
"""

import argparse
import copy
import glob
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))

import minions_lattice_learner as L  # noqa: E402
import minions_steps_learner as SL  # noqa: E402

# Re-export canonical V1-dead lview_v2 channel definitions from minions_lattice_learner (single source of truth).
V2_DEAD_PLANES = L.V2_DEAD_PLANES
V2_DEAD_POS_SCALARS = L.V2_DEAD_POS_SCALARS
V2_DEAD_EXTRA_SCALARS = L.V2_DEAD_EXTRA_SCALARS
V2_DEAD_ALL_SCALARS = L.V2_DEAD_ALL_SCALARS
t2_dead_input_indices = L.t2_dead_input_indices
net1_dead_input_indices = L.net1_dead_input_indices


def zero_v2_dead_channels(net1, t2):
    """Zero untouched V1-dead columns in net1.stem[0].weight and t2.inp[0].weight and assert exact 0.0."""
    info = L.zero_v2_dead_channels(net1=net1, t2=t2, c_trunk=net1.stem[0].out_channels)
    assert all(v == 0.0 for v in info["t2_norm_after"].values()), f"t2 dead columns not zeroed: {info['t2_norm_after']}"
    assert all(v == 0.0 for v in info["net1_norm_after"].values()), f"net1 dead columns not zeroed: {info['net1_norm_after']}"
    return info


def verify_gpool_state(net1, t2, expect_zero=True):
    """Verify ResBlocks have global pooling bias weights (and exact zero init when expected)."""
    gp_tensors = {}
    for prefix, mod in (("net1", net1), ("t2", t2)):
        for k, v in mod.state_dict().items():
            if ".gp." in k:
                gp_tensors[f"{prefix}.{k}"] = float(v.abs().max().item())
    assert gp_tensors, "expected .gp. tensors in net1/t2 when --gpool is enabled"
    if expect_zero:
        bad = {k: v for k, v in gp_tensors.items() if v != 0.0}
        assert not bad, f"expected zero-initialized gpool weights, got non-zero: {bad}"
    return gp_tensors


def _make_v1_v2_pair(batch, dev, seed=0):
    """Build synthetic V1-valid (rx_v1, nx_v1) and V2-perturbed (rx_v2, nx_v2) dense inputs."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rand_v1(is_root):
        planes = torch.zeros(batch, SL.SPARSE_PLANES, SL.N, SL.N)
        n_planes = L.POS_PLANES if is_root else 24
        planes[:, :n_planes] = (torch.rand(batch, n_planes, SL.N, SL.N, generator=g) < 0.08).float()
        scal = torch.rand(batch, SL.N_SCALARS, generator=g)
        for s in V2_DEAD_ALL_SCALARS:
            scal[:, s] = 0.0
        x_v1 = torch.cat([planes.reshape(batch, SL.SPARSE_DIM), scal], 1)

        planes_v2 = planes.clone()
        scal_v2 = scal.clone()
        if not is_root:
            planes_v2[:, 24] = (torch.rand(batch, SL.N, SL.N, generator=g) < 0.35).float()
            for s in V2_DEAD_EXTRA_SCALARS:
                scal_v2[:, s] = torch.randn(batch, generator=g) * 2.5
        for s in V2_DEAD_POS_SCALARS:
            scal_v2[:, s] = torch.randn(batch, generator=g) * 2.5
        x_v2 = torch.cat([planes_v2.reshape(batch, SL.SPARSE_DIM), scal_v2], 1)
        return x_v1.to(dev), x_v2.to(dev)

    rx_v1, rx_v2 = rand_v1(is_root=True)
    nx_v1, nx_v2 = rand_v1(is_root=False)
    return rx_v1, rx_v2, nx_v1, nx_v2


@torch.no_grad()
def verify_v2_function_preservation(net1_ref, t2_ref, net1_v2, t2_v2, dev, batch=16, check_t2_ref=True, seed=0):
    """Prove 0.0000 max abs diff at step 0 across V1 -> V2 + gpool conversion."""
    for m in (net1_ref, t2_ref, net1_v2, t2_v2):
        m.eval()
    rx_v1, rx_v2, nx_v1, nx_v2 = _make_v1_v2_pair(batch, dev, seed=seed)

    tr_ref = L.Trunk(net1_ref).eval()
    tr_v2 = L.Trunk(net1_v2).eval()

    h_ref, _ = tr_ref(rx_v1)
    h_v1, _ = tr_v2(rx_v1)
    h_v2, _ = tr_v2(rx_v2)

    o_ref = t2_ref(h_ref, nx_v1)
    o_v1 = t2_v2(h_v1, nx_v1)
    o_v2 = t2_v2(h_v2, nx_v2)

    # Also test root value (t2 called on (h, rx)) for V1 vs V2 root inputs.
    r_ref = t2_ref(h_ref, rx_v1)
    r_v1 = t2_v2(h_v1, rx_v1)
    r_v2 = t2_v2(h_v2, rx_v2)

    diffs = {
        "trunk_h_ref_vs_v1": float((h_ref - h_v1).abs().max().item()),
        "trunk_h_ref_vs_v2": float((h_ref - h_v2).abs().max().item()),
        "t2_logit_v1_vs_v2": float((o_v1[0] - o_v2[0]).abs().max().item()),
        "t2_vlog_v1_vs_v2": float((o_v1[1] - o_v2[1]).abs().max().item()),
        "t2_v2_v1_vs_v2": float((o_v1[2] - o_v2[2]).abs().max().item()),
        "t2_extra_v1_vs_v2": float((o_v1[3] - o_v2[3]).abs().max().item()),
        "t2_root_v1_vs_v2": float((r_v1[2] - r_v2[2]).abs().max().item()),
    }
    if check_t2_ref:
        diffs |= {
            "t2_logit_ref_vs_v2": float((o_ref[0] - o_v2[0]).abs().max().item()),
            "t2_vlog_ref_vs_v2": float((o_ref[1] - o_v2[1]).abs().max().item()),
            "t2_v2_ref_vs_v2": float((o_ref[2] - o_v2[2]).abs().max().item()),
            "t2_extra_ref_vs_v2": float((o_ref[3] - o_v2[3]).abs().max().item()),
            "t2_root_ref_vs_v2": float((r_ref[2] - r_v2[2]).abs().max().item()),
        }
    else:
        # Even when prior logits were swapped from a head-only distillation, values & energy must be unchanged!
        diffs |= {
            "t2_vlog_ref_vs_v2": float((o_ref[1] - o_v2[1]).abs().max().item()),
            "t2_v2_ref_vs_v2": float((o_ref[2] - o_v2[2]).abs().max().item()),
            "t2_extra_ref_vs_v2": float((o_ref[3] - o_v2[3]).abs().max().item()),
            "t2_root_ref_vs_v2": float((r_ref[2] - r_v2[2]).abs().max().item()),
        }
    max_diff = max(diffs.values())
    tol = 1e-6 if dev.type == "cuda" else 0.0
    assert max_diff <= tol, f"step-0 function preservation failed (max_diff={max_diff} > {tol}): {diffs}"
    return max_diff, diffs


def apply_t2_prior_seed(t2, prior_path, alpha, dev):
    """Blend ONLY the prior-logit half of t2.kid from a distilled t2.pt checkpoint."""
    sd_p = L.translate_t2(torch.load(prior_path, map_location=dev), t2.lview)
    sd_b = t2.state_dict()
    body_diffs = [
        float((sd_b[k].float() - sd_p[k].float()).abs().max().item())
        for k in sd_p
        if k in sd_b and not k.startswith("kid.") and ".gp." not in k and sd_b[k].dtype.is_floating_point
    ]
    max_body_diff = max(body_diffs) if body_diffs else 0.0
    if max_body_diff > 1e-5:
        print(
            f"warning: --t2-prior-from {prior_path} has max body weight diff {max_body_diff:.4f} vs base t2 "
            "(head-only prior transfer assumes matching body, e.g. pdistill/t2clean_head/t2.pt; "
            "use --t2-init to replace the full t2 tower)"
        )
    s = t2.slots
    with torch.no_grad():
        t2.kid.weight[:s].mul_(1.0 - alpha).add_(sd_p["kid.weight"][:s], alpha=alpha)
        t2.kid.bias[:s].mul_(1.0 - alpha).add_(sd_p["kid.bias"][:s], alpha=alpha)
    print(f"blended t2 prior head from {prior_path} (alpha={alpha}, body max diff={max_body_diff:.2e})")
    return max_body_diff


def _load_t1_records(data_dirs, max_records=0, seed=0):
    """Load turn-start t1 records from one or more lattice-gen data directories."""
    t1_dirs = [os.path.join(d, "t1") if os.path.isdir(os.path.join(d, "t1")) else d for d in data_dirs]
    r1, _, nf = SL.load_chunks(t1_dirs)
    keep = L.turn_records(r1)
    r1 = r1[keep]
    if max_records > 0 and len(r1) > max_records:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(r1), max_records, replace=False)
        idx.sort()
        r1 = r1[idx]
    print(f"loaded {len(r1)} turn-start t1 records from {nf} chunks across {len(data_dirs)} dir(s)")
    return r1


@torch.no_grad()
def _eval_head_metrics(head, h_fp16, y_t2, y_t1, y_tgt, dev, batch=1024):
    head.eval()
    preds = []
    for i in range(0, len(h_fp16), batch):
        preds.append(torch.sigmoid(head(h_fp16[i : i + batch].to(dev).float())).cpu())
    p = torch.cat(preds)
    yt2 = y_t2.cpu()
    yt1 = y_t1.cpu()
    ytgt = y_tgt.cpu()

    def stats(target):
        err = p - target
        mae = float(err.abs().mean().item())
        rmse = float(err.pow(2).mean().sqrt().item())
        var = float(((target - target.mean()).pow(2)).mean().item())
        r2 = float(1.0 - err.pow(2).mean().item() / max(var, 1e-12))
        return mae, rmse, r2

    mae_t2, rmse_t2, r2_t2 = stats(yt2)
    mae_t1, rmse_t1, r2_t1 = stats(yt1)
    mae_tgt, rmse_tgt, r2_tgt = stats(ytgt)
    return {
        "mae_vs_t2": mae_t2,
        "rmse_vs_t2": rmse_t2,
        "r2_vs_t2": r2_t2,
        "mae_vs_t1": mae_t1,
        "rmse_vs_t1": rmse_t1,
        "r2_vs_t1": r2_t1,
        "mae_vs_tgt": mae_tgt,
        "rmse_vs_tgt": rmse_tgt,
        "r2_vs_tgt": r2_tgt,
    }


def warmfit_t1_head(
    trunk,
    t2,
    r1,
    dev,
    epochs=25,
    batch=512,
    lr=3e-3,
    wd=1e-4,
    t1_target_blend=0.0,
    match_pos_value=False,
    reinit_head=False,
    target_mae=0.008,
    target_r2=0.99,
    seed=0,
):
    """Freeze trunk & t2, precompute (h, t2_root_val), and fit net1.head for --t1-trunk."""
    t0 = time.time()
    torch.manual_seed(seed)
    trunk.eval()
    t2.eval()
    for p in list(trunk.net.stem.parameters()) + list(trunk.net.blocks.parameters()) + list(t2.parameters()):
        p.requires_grad_(False)

    head = trunk.net.head
    if reinit_head:
        for m in head.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    for p in head.parameters():
        p.requires_grad_(True)
    # Reset stale BN running stats in net1.head (gen1356 used --t1-node so head.bn was never updated).
    for m in head.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()

    # Precompute frozen trunk images h (fp16 on CPU to keep VRAM tiny) and t2 root probabilities.
    xs1 = SL.SparseSet(r1, dev)
    y_t1_all = torch.from_numpy(r1["target"].astype(np.float32))
    n = len(r1)
    c_trunk = trunk.net.stem[0].out_channels
    h_all = torch.empty((n, c_trunk, SL.N, SL.N), dtype=torch.float16)
    y_t2_all = torch.empty((n,), dtype=torch.float32)

    pre_bs = 512
    with torch.no_grad():
        for i in range(0, n, pre_bs):
            j = min(i + pre_bs, n)
            idx = torch.arange(i, j, device=dev)
            x = xs1.dense(idx)
            h, _ = trunk(x)
            out = t2(h, x)
            logit_t2 = out[3][:, 0] if (t2.lview and match_pos_value) else out[2]
            h_all[i:j] = h.half().cpu()
            y_t2_all[i:j] = torch.sigmoid(logit_t2).cpu()
    del xs1
    print(
        f"precomputed {n} trunk images ({h_all.numel() * 2 / 1e6:.1f} MB fp16) & t2 root targets in {time.time() - t0:.1f}s "
        f"(t2 mean={y_t2_all.mean():.3f} std={y_t2_all.std():.3f})"
    )

    # Deterministic 90/10 train/val split.
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = max(min(n // 10, 10000), 1 if n >= 2 else 0)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:] if n_val < n else perm

    y_tgt_all = (1.0 - t1_target_blend) * y_t2_all + t1_target_blend * y_t1_all
    y_logit_all = torch.logit(y_tgt_all.clamp(1e-4, 1.0 - 1e-4))

    # Baseline on the exact same val split: how closely t2's own root value matches t1 search targets.
    t2_err = y_t2_all[val_idx] - y_t1_all[val_idx]
    t1_var = float(((y_t1_all[val_idx] - y_t1_all[val_idx].mean()).pow(2)).mean().item())
    t2_baseline = {
        "mae_vs_t1": float(t2_err.abs().mean().item()),
        "rmse_vs_t1": float(t2_err.pow(2).mean().sqrt().item()),
        "r2_vs_t1": float(1.0 - t2_err.pow(2).mean().item() / max(t1_var, 1e-12)),
    }

    before = _eval_head_metrics(head, h_all[val_idx], y_t2_all[val_idx], y_t1_all[val_idx], y_tgt_all[val_idx], dev)
    print(
        f"net1.head before warm-fit: val MAE_vs_t2={before['mae_vs_t2']:.5f} R2_vs_t2={before['r2_vs_t2']:.5f} "
        f"| baseline t2 MAE_vs_t1={t2_baseline['mae_vs_t1']:.5f} R2_vs_t1={t2_baseline['r2_vs_t1']:.5f}"
    )

    steps_per_epoch = max((len(tr_idx) + batch - 1) // batch, 1)
    total_steps = max(epochs * steps_per_epoch, 1)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.1)

    best_mae = float("inf")
    best_sd = copy.deepcopy(head.state_dict())
    g_tr = torch.Generator().manual_seed(seed + 1)

    for ep in range(epochs):
        head.train()
        order = tr_idx[torch.randperm(len(tr_idx), generator=g_tr)]
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, len(order), batch):
            bi = order[i : i + batch]
            hb = h_all[bi].to(dev).float()
            yb = y_tgt_all[bi].to(dev)
            lb = y_logit_all[bi].to(dev)
            pred = head(hb)
            loss = F.mse_loss(torch.sigmoid(pred), yb) + 0.02 * F.mse_loss(pred, lb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_batches += 1
        if (ep + 1) % max(epochs // 5, 1) == 0 or ep == epochs - 1:
            m = _eval_head_metrics(head, h_all[val_idx], y_t2_all[val_idx], y_t1_all[val_idx], y_tgt_all[val_idx], dev)
            if m["mae_vs_tgt"] < best_mae:
                best_mae = m["mae_vs_tgt"]
                best_sd = copy.deepcopy(head.state_dict())
            print(
                f"  epoch {ep + 1:2d}/{epochs} loss={ep_loss / max(n_batches, 1):.6f} "
                f"val MAE_vs_tgt={m['mae_vs_tgt']:.5f} MAE_vs_t2={m['mae_vs_t2']:.5f} R2_vs_t2={m['r2_vs_t2']:.5f} "
                f"MAE_vs_t1={m['mae_vs_t1']:.5f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    head.load_state_dict(best_sd)

    # Exact cumulative-average BN recalibration on net1.head.bn (critical for downstream --freeze-bn!).
    bns = [m for m in head.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if bns:
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
        head.train()
        with torch.no_grad():
            for i in range(0, len(tr_idx), batch):
                bi = tr_idx[i : i + batch]
                head(h_all[bi].to(dev).float())
        for m in bns:
            m.momentum = 0.1
    head.eval()

    after = _eval_head_metrics(head, h_all[val_idx], y_t2_all[val_idx], y_t1_all[val_idx], y_tgt_all[val_idx], dev)
    passed = after["mae_vs_t2"] < target_mae and after["r2_vs_t2"] > target_r2
    print(
        f"net1.head after warm-fit + BN recal: val MAE_vs_t2={after['mae_vs_t2']:.5f} "
        f"R2_vs_t2={after['r2_vs_t2']:.5f} MAE_vs_t1={after['mae_vs_t1']:.5f} "
        f"(baseline t2 MAE_vs_t1={t2_baseline['mae_vs_t1']:.5f}) ({time.time() - t0:.1f}s)"
    )
    if passed:
        print(
            f"[PASS] net1.head warm-fit meets exact-match threshold "
            f"(MAE_vs_t2 {after['mae_vs_t2']:.5f} < {target_mae}, R2_vs_t2 {after['r2_vs_t2']:.5f} > {target_r2})"
        )
    else:
        print(
            f"[WARN] net1.head warm-fit did NOT reach exact-match threshold "
            f"(MAE_vs_t2={after['mae_vs_t2']:.5f} vs <{target_mae}, R2_vs_t2={after['r2_vs_t2']:.5f} vs >{target_r2}): "
            f"ValueHead (8-ch 1x1 conv on frozen 8-block trunk) shifts Tier-1 vs 14-block t2 root value. "
            f"A/B test this --t1-trunk seed against --src (or try --t1-target-blend 0.3), or export with --t1-node "
            f"(and T1_TRUNK=0) for exact 0.0000 step-0 Tier-1 preservation."
        )
    return {
        "before": before,
        "after": after,
        "t2_baseline": t2_baseline,
        "meets_exact_threshold": passed,
        "target_mae": target_mae,
        "target_r2": target_r2,
        "n_records": n,
        "n_val": n_val,
        "epochs": epochs,
        "blend": t1_target_blend,
    }


def export_seed_checkpoint(net1, t2, out_dir, dev, meta_info, src_dir=None, t1_trunk=True, export_steps_onnx=True):
    """Save weights, export ONNX (--t1-trunk or --t1-node, lview_v2=True), and copy auxiliary heads."""
    os.makedirs(out_dir, exist_ok=True)
    net1.eval()
    t2.eval()
    trunk = L.Trunk(net1).to(dev).eval()
    torch.save(net1.state_dict(), os.path.join(out_dir, "net.pt"))
    torch.save(t2.state_dict(), os.path.join(out_dir, "t2.pt"))
    L.export_onnx(trunk, t2, out_dir, dev, t1_node=not t1_trunk, t1_trunk=t1_trunk, lview_v2=True)
    if export_steps_onnx:
        SL.export_onnx(net1, out_dir, dev)

    # Copy auxiliary distribution heads (cdf/cdf2/rank) from source checkpoint if present.
    copied_aux = []
    if src_dir:
        for fn in ("cdf.pt", "cdf_sh4.pt", "cdf2.pt", "cdf2_sh4.pt", "cdf2_kth.pt", "cdf.bin", "rank.pt"):
            s = os.path.join(src_dir, fn)
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(out_dir, fn))
                copied_aux.append(fn)

    full_meta = meta_info | {
        "lview": True,
        "lview_v2": True,
        "t1_trunk": t1_trunk,
        "t1_node": not t1_trunk,
        "gpool": True,
        "t1_from_t2": False,
        "copied_aux": copied_aux,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(full_meta, f, indent=1)
    mode = "t1_trunk=true" if t1_trunk else "t1_trunk=false (exact t1_node)"
    print(f"exported V2 warm-start seed to {out_dir} (lview_v2=true, {mode}, gpool=true)")


def run_self_test():
    """Fast CPU-only synthetic self-test covering zeroing, gpool, head warm-fit, ONNX export & reload."""
    print("=== prepare_v2_resume.py --self-test (CPU) ===")
    dev = torch.device("cpu")
    torch.manual_seed(42)
    t1_arch, t2_arch = "pos:16x2", "16x2"
    ch, blocks, heads = L.parse_arch(t2_arch)

    with tempfile.TemporaryDirectory(prefix="v2_resume_selftest_") as tmp:
        src_dir = os.path.join(tmp, "src_v1")
        out_dir = os.path.join(tmp, "out_v2")
        os.makedirs(src_dir, exist_ok=True)

        # 1. Build a synthetic V1 checkpoint WITHOUT gpool and WITH non-zero dead input weights.
        SL.NORM = "bn"
        SL.GPOOL = False
        net1_ref = L.build_t1(t1_arch).to(dev)
        t2_ref = L.T2Net(net1_ref.stem[0].out_channels, ch, blocks, lview=True, heads=heads).to(dev)
        # Ensure dead columns definitely start non-zero.
        with torch.no_grad():
            for col in net1_dead_input_indices(net1_ref):
                net1_ref.stem[0].weight[:, col].fill_(0.5)
            for col in t2_dead_input_indices(net1_ref.stem[0].out_channels):
                t2_ref.inp[0].weight[:, col].fill_(0.5)
            # Make t2 node value depend non-trivially on trunk h so head warm-fit has real signal.
            nn.init.normal_(t2_ref.vfc[2].weight, std=0.3)
        net1_ref.eval()
        t2_ref.eval()
        torch.save(net1_ref.state_dict(), os.path.join(src_dir, "net.pt"))
        torch.save(t2_ref.state_dict(), os.path.join(src_dir, "t2.pt"))
        with open(os.path.join(src_dir, "meta.json"), "w") as f:
            json.dump({"t1_arch": t1_arch, "arch": t2_arch, "lview": True, "norm": "bn"}, f)

        # 2. Load with --gpool enabled and zero dead input columns.
        SL.GPOOL = True
        net1 = L.build_t1(t1_arch).to(dev)
        t2 = L.T2Net(net1.stem[0].out_channels, ch, blocks, lview=True, heads=heads).to(dev)
        L.load_lenient(net1, L.pos_from_res(torch.load(os.path.join(src_dir, "net.pt"), map_location=dev)), "tier 1")
        L.load_lenient(t2, L.translate_t2(torch.load(os.path.join(src_dir, "t2.pt"), map_location=dev), True), "tier 2")

        gp_info = verify_gpool_state(net1, t2, expect_zero=True)
        z_info = zero_v2_dead_channels(net1, t2)
        assert all(v > 0.0 for v in z_info["t2_norm_before"].values())
        assert all(v > 0.0 for v in z_info["net1_norm_before"].values())
        assert all(v == 0.0 for v in z_info["t2_norm_after"].values())
        assert all(v == 0.0 for v in z_info["net1_norm_after"].values())

        max_diff, diffs = verify_v2_function_preservation(net1_ref, t2_ref, net1, t2, dev, batch=16, check_t2_ref=True)
        print(f"  [OK] zeroed dead columns (t2={z_info['t2_cols']}, net1={z_info['net1_cols']})")
        print(f"  [OK] gpool tensors verified ({len(gp_tensors_keys := list(gp_info.keys()))} tensors, all exact 0.0)")
        print(f"  [OK] step-0 V1->V2 function preservation max abs diff = {max_diff:.1e}")

        # 3. Synthetic t1 records -> warm-fit net1.head.
        n_syn = 128
        r1 = np.zeros(n_syn, dtype=SL.REC_DTYPE)
        rng = np.random.default_rng(7)
        for i in range(n_syn):
            k = int(rng.integers(4, 14))
            r1["n_active"][i] = k
            r1["stage"][i] = 0
            r1["visits"][i] = 800
            r1["target"][i] = float(rng.uniform(0.1, 0.9))
            # Active indices strictly in position planes 0..13 (turn start).
            r1["active"][i, :k] = rng.choice(L.POS_PLANES * SL.CELLS, size=k, replace=False)
            r1["scalars"][i, :L.POS_SCALARS] = rng.uniform(0.0, 1.0, size=L.POS_SCALARS)
            for s in V2_DEAD_POS_SCALARS:
                r1["scalars"][i, s] = 0.0
        trunk = L.Trunk(net1).to(dev)
        wf = warmfit_t1_head(trunk, t2, r1, dev, epochs=15, batch=32, lr=5e-3, seed=42)
        assert wf["after"]["mae_vs_t2"] < wf["before"]["mae_vs_t2"], f"warm-fit did not improve MAE: {wf}"

        # 4. Export ONNX + metadata and verify every artifact.
        export_seed_checkpoint(
            net1,
            t2,
            out_dir,
            dev,
            {"t1_arch": t1_arch, "arch": t2_arch, "norm": "bn", "v2_zero_max_abs_diff": max_diff, "warmfit": wf},
            src_dir=src_dir,
        )
        for fn in ("net.pt", "t2.pt", "tier1.onnx", "tier2.onnx", "lattice.json", "meta.json"):
            p = os.path.join(out_dir, fn)
            assert os.path.exists(p) and os.path.getsize(p) > 0, f"missing or empty artifact {p}"
        for fn in ("value.onnx", "value_sparse.onnx"):
            p = os.path.join(out_dir, fn)
            if os.path.exists(p):
                assert os.path.getsize(p) > 0, f"empty optional artifact {p}"
        meta = json.load(open(os.path.join(out_dir, "meta.json")))
        lat = json.load(open(os.path.join(out_dir, "lattice.json")))
        assert meta.get("lview_v2") is True, meta
        assert meta.get("t1_trunk") is True, meta
        assert meta.get("t1_node") is False, meta
        assert meta.get("gpool") is True, meta
        assert lat.get("lview_v2") is True, lat
        assert L.lview_v2_of(os.path.join(out_dir, "net.pt")) is True
        assert L.has_gpool(os.path.join(out_dir, "net.pt")) is True
        assert L.has_gpool(os.path.join(out_dir, "t2.pt")) is True
        print("  [OK] exported tier1.onnx (--t1-trunk), tier2.onnx, value*.onnx, lattice.json & meta.json (lview_v2=true)")
    print("=== --self-test PASSED ===")


def main():
    ap = argparse.ArgumentParser(description="Prepare function-preserving lview_v2 + gpool + t1-trunk warm-start seed.")
    ap.add_argument("--src", help="source V1 net directory (e.g. data/models/minions/lattice537/nets/gen1356)")
    ap.add_argument("--out", help="destination seed net directory (e.g. data/models/minions/lattice537/nets/gen1366)")
    ap.add_argument("--data", nargs="+", default=[], help="lattice-gen data dirs (holding t1/) for warm-fitting net1.head")
    ap.add_argument("--t2-init", default="", help="optional replacement full t2.pt checkpoint")
    ap.add_argument("--t2-prior-from", default="", help="optional head-only distilled t2.pt (blends kid prior half only)")
    ap.add_argument("--t2-prior-alpha", type=float, default=1.0, help="blend weight for --t2-prior-from (default 1.0)")
    ap.add_argument("--head-epochs", type=int, default=25, help="warm-fit epochs for net1.head (default 25)")
    ap.add_argument("--head-batch", type=int, default=512, help="warm-fit batch size (default 512)")
    ap.add_argument("--head-lr", type=float, default=3e-3, help="warm-fit peak learning rate (default 3e-3)")
    ap.add_argument("--t1-target-blend", type=float, default=0.0, help="blend weight on dataset t1 targets vs t2 root value (default 0.0; e.g. 0.3 for target-blended warm-fit)")
    ap.add_argument("--target-mae", type=float, default=0.008, help="exact-match PASS/WARN threshold on val MAE_vs_t2 (default 0.008)")
    ap.add_argument("--target-r2", type=float, default=0.99, help="exact-match PASS/WARN threshold on val R2_vs_t2 (default 0.99)")
    ap.add_argument("--no-t1-trunk", "--t1-node", dest="t1_node", action="store_true", help="export tier1.onnx using t2 root node value (exact 0.0000 step-0 T1 preservation; skips net1.head warm-fit)")
    ap.add_argument("--match-pos-value", action="store_true", help="match t2 position-value output (sv[:,1]) instead of node value (sv[:,0])")
    ap.add_argument("--reinit-head", action="store_true", help="re-initialize net1.head weights before warm-fitting")
    ap.add_argument("--skip-warmfit", action="store_true", help="skip net1.head warm-fit (only zero dead cols, enable gpool, export)")
    ap.add_argument("--max-records", type=int, default=0, help="cap t1 records loaded for warm-fit (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-steps-export-onnx", action="store_true", help="skip exporting legacy steps-format value.onnx and value_sparse.onnx")
    ap.add_argument("--dry-run", action="store_true", help="run on CPU into a temp dir (unless --out given) and verify all invariants")
    ap.add_argument("--self-test", action="store_true", help="run fast synthetic CPU unit test and exit")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.src:
        ap.error("--src is required unless --self-test is passed")
    if not args.out and not args.dry_run:
        ap.error("--out is required unless --dry-run or --self-test is passed")
    if not (0.0 <= args.t1_target_blend <= 1.0):
        sys.exit(f"--t1-target-blend must be in [0, 1], got {args.t1_target_blend}")
    if not (0.0 <= args.t2_prior_alpha <= 1.0):
        sys.exit(f"--t2-prior-alpha must be in [0, 1], got {args.t2_prior_alpha}")

    dev = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")
    src_meta = json.load(open(os.path.join(args.src, "meta.json")))
    t1_arch = src_meta["t1_arch"]
    t2_arch = src_meta["arch"]
    norm = src_meta.get("norm", "bn")
    ch, blocks, heads = L.parse_arch(t2_arch)
    src_t1 = os.path.join(args.src, "net.pt")
    src_t2 = args.t2_init or os.path.join(args.src, "t2.pt")
    src_had_gpool = L.has_gpool(src_t1) or L.has_gpool(src_t2)

    print(f"source: {args.src} (t1={t1_arch}, t2={t2_arch}, norm={norm}, dev={dev})")

    # Build reference model (pre-zero, pre-gpool if source had no gpool) for step-0 equivalence check.
    SL.NORM = norm
    SL.GPOOL = src_had_gpool
    net1_ref = L.build_t1(t1_arch).to(dev)
    L.load_lenient(net1_ref, L.pos_from_res(torch.load(src_t1, map_location=dev)), "ref tier 1")
    t2_ref = L.T2Net(net1_ref.stem[0].out_channels, ch, blocks, lview=True, heads=heads).to(dev)
    L.load_lenient(t2_ref, L.translate_t2(torch.load(src_t2, map_location=dev), True), "ref tier 2")

    # Build V2 target model with --gpool enabled.
    SL.GPOOL = True
    net1 = L.build_t1(t1_arch).to(dev)
    L.load_lenient(net1, L.pos_from_res(torch.load(src_t1, map_location=dev)), "v2 tier 1")
    t2 = L.T2Net(net1.stem[0].out_channels, ch, blocks, lview=True, heads=heads).to(dev)
    L.load_lenient(t2, L.translate_t2(torch.load(src_t2, map_location=dev), True), "v2 tier 2")

    gp_info = verify_gpool_state(net1, t2, expect_zero=not src_had_gpool)
    print(f"gpool verified: {len(gp_info)} tensors (max abs={max(gp_info.values()):.1e})")

    prior_body_diff = None
    if args.t2_prior_from:
        prior_body_diff = apply_t2_prior_seed(t2, args.t2_prior_from, args.t2_prior_alpha, dev)

    z_info = zero_v2_dead_channels(net1, t2)
    print(
        f"zeroed V1-dead lview_v2 columns: "
        f"t2={z_info['t2_cols']} (before max norm {max(z_info['t2_norm_before'].values()):.4f} -> 0.0), "
        f"net1={z_info['net1_cols']} (before max norm {max(z_info['net1_norm_before'].values()):.4f} -> 0.0)"
    )

    max_diff, diffs = verify_v2_function_preservation(
        net1_ref,
        t2_ref,
        net1,
        t2,
        dev,
        batch=16,
        check_t2_ref=not bool(args.t2_prior_from),
        seed=args.seed,
    )
    print(f"step-0 function preservation verified: max abs diff = {max_diff:.2e}")
    del net1_ref, t2_ref

    t1_trunk = not args.t1_node
    wf_info = None
    if t1_trunk and not args.skip_warmfit:
        data_dirs = args.data
        if not data_dirs:
            # Default to data/gen1356..gen1365 beside the source nets/ directory if present.
            parent = os.path.dirname(os.path.dirname(os.path.abspath(args.src)))
            data_dirs = sorted(glob.glob(os.path.join(parent, "data", "gen13[56][0-9]")))
            data_dirs = [d for d in data_dirs if int(os.path.basename(d)[3:]) >= 1356 and os.path.isdir(os.path.join(d, "t1"))]
        if not data_dirs:
            sys.exit("no --data dirs given (and no default data/gen1356..gen1365 found); pass --data, --t1-node, or --skip-warmfit")
        r1 = _load_t1_records(data_dirs, max_records=args.max_records, seed=args.seed)
        trunk = L.Trunk(net1).to(dev)
        wf_info = warmfit_t1_head(
            trunk,
            t2,
            r1,
            dev,
            epochs=args.head_epochs,
            batch=args.head_batch,
            lr=args.head_lr,
            t1_target_blend=args.t1_target_blend,
            match_pos_value=args.match_pos_value,
            reinit_head=args.reinit_head,
            target_mae=args.target_mae,
            target_r2=args.target_r2,
            seed=args.seed,
        )

    meta_out = {
        "source": args.src,
        "t2_init": src_t2,
        "t2_prior_from": args.t2_prior_from or None,
        "t2_prior_alpha": args.t2_prior_alpha if args.t2_prior_from else None,
        "t2_prior_body_diff": prior_body_diff,
        "t1_arch": t1_arch,
        "arch": t2_arch,
        "norm": norm,
        "v2_zero_cols_t2": z_info["t2_cols"],
        "v2_zero_cols_net1": z_info["net1_cols"],
        "v2_zero_max_abs_diff": max_diff,
        "warmfit": wf_info,
    }

    if args.dry_run and not args.out:
        with tempfile.TemporaryDirectory(prefix="v2_resume_dryrun_") as tmp:
            export_seed_checkpoint(
                net1, t2, tmp, dev, meta_out,
                src_dir=args.src, t1_trunk=t1_trunk, export_steps_onnx=not args.no_steps_export_onnx,
            )
            meta_chk = json.load(open(os.path.join(tmp, "meta.json")))
            lat_chk = json.load(open(os.path.join(tmp, "lattice.json")))
            assert meta_chk["lview_v2"] is True and lat_chk["lview_v2"] is True
            assert meta_chk["t1_trunk"] is t1_trunk
            assert meta_chk["t1_node"] is (not t1_trunk)
            assert os.path.getsize(os.path.join(tmp, "tier1.onnx")) > 0
            assert os.path.getsize(os.path.join(tmp, "tier2.onnx")) > 0
            print("dry-run export check PASSED (temporary dir cleaned up)")
    else:
        export_seed_checkpoint(
            net1, t2, args.out, dev, meta_out,
            src_dir=args.src, t1_trunk=t1_trunk, export_steps_onnx=not args.no_steps_export_onnx,
        )


if __name__ == "__main__":
    main()
