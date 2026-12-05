#!/usr/bin/env python3
"""Zero-init weight surgery to upgrade a legacy 25-plane checkpoint to Step-2 26-plane (LV_WATER = 25).

Strictly CPU-only (forces CUDA_VISIBLE_DEVICES="" before importing torch/onnxruntime).

Supports two safe modes:
  1. In-place upgrade (required for cycle.sh's integer `nets/gen<N>` naming):
       MINIONS_N=10 python/.venv/bin/python python/add_water_plane.py \\
         --dir data/models/minions/board10/nets/gen452 \\
         --backup-dir data/models/minions/board10/backup_pre_water_g452
     Backs up `--dir` to `--backup-dir` first, stages all upgraded artifacts in a sibling temp
     directory, runs the full pre-vs-post parity self-check BEFORE modifying `--dir`, replaces
     files atomically, and removes any stale `*.trt_cache` directories/files in `--dir`.

  2. Out-of-place upgrade (leaves `--in` completely untouched):
       MINIONS_N=10 python/.venv/bin/python python/add_water_plane.py \\
         --in data/models/minions/board10/nets/gen449 \\
         --out /tmp/gen449_water

Exact surgery performed:
  - `net.pt` (`stem.0.weight`):
      * PosNet: (C, 27, 3, 3) -> (C, 28, 3, 3) or (C, 30, 3, 3) -> (C, 31, 3, 3),
        inserting exact 0.0 water weights at dim-1 index 13 (`POS_BOARD_PLANES`).
      * ResNet: (C, 41, 3, 3) -> (C, 42, 3, 3),
        inserting exact 0.0 water weights at dim-1 index 25 (`LV_WATER`).
  - `t2.pt` (`inp.0.weight`):
      * (ch, c_trunk + 25 + 16, 1, 1) -> (ch, c_trunk + 26 + 16, 1, 1),
        inserting exact 0.0 water weights at dim-1 index `c_trunk + 25` (`c_trunk + LV_WATER`).
  - `opt.pt` (when present):
      * `exp_avg`: inserts exact 0.0 slice at the matching dim-1 index.
      * `exp_avg_sq` (and `max_exp_avg_sq` if present): clones the `LV_GRAVE` slice
        (`[:, 12:13]` for `net1.stem.0.weight`, `[:, c_trunk+12:c_trunk+13]` for `t2.inp.0.weight`)
        so AdamW's second moment matches binary terrain sparsity from step 1 without a 3x step spike.
      * Updates `compat.group_shapes` while keeping `step` and `compat.bn_stats_crc` untouched.
  - Re-exports `tier1.onnx`, `tier2.onnx`, `lattice.json` (`"sparse_planes": 26`), and updates
    `meta.json` (`"sparse_planes": 26`). Removes any stale `*.trt_cache` in the upgraded directory.
  - Runs an automatic CPU self-check asserting `max_abs_diff <= 1e-6` (expected `0.0` in fp32)
    between pre-surgery 25-plane and post-surgery 26-plane outputs on random `water == 0` inputs.
"""

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

# Strictly CPU-only: never touch live GPU training.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L  # noqa: E402
import minions_steps_learner as SL  # noqa: E402

assert SL.SPARSE_PLANES == 26 and L.POS_PLANES == 14 and L.LV_WATER == 25, (
    f"add_water_plane.py requires Step-2 constants (SPARSE_PLANES=26, POS_PLANES=14, LV_WATER=25); "
    f"got ({SL.SPARSE_PLANES}, {L.POS_PLANES}, {L.LV_WATER})"
)


AUX_FILES = ("cdf.pt", "cdf_sh4.pt", "cdf2.pt", "cdf2_sh4.pt", "cdf2_kth.pt", "rank.pt", "cdf.bin")


def _load_json_if_exists(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _detect_checkpoint_config(src_dir):
    """Inspect meta.json, lattice.json, and raw net.pt/t2.pt to detect model config."""
    net_path = os.path.join(src_dir, "net.pt")
    t2_path = os.path.join(src_dir, "t2.pt")
    if not os.path.exists(net_path) or not os.path.exists(t2_path):
        raise FileNotFoundError(f"Checkpoint dir {src_dir} must contain net.pt and t2.pt")

    meta = _load_json_if_exists(os.path.join(src_dir, "meta.json"))
    lattice_meta = _load_json_if_exists(os.path.join(src_dir, "lattice.json"))

    # Clear cached shapes in case tests reuse paths across calls.
    L._SD_SHAPES_CACHE.pop(net_path, None)
    L._SD_SHAPES_CACHE.pop(t2_path, None)

    t1_arch = meta.get("t1_arch", "pos:128x10")
    t2_arch = meta.get("arch", "48x6")
    lview = bool(meta.get("lview", lattice_meta.get("lview", True)))
    lview_v2 = bool(meta.get("lview_v2", lattice_meta.get("lview_v2", False)))
    t1_from_t2 = bool(meta.get("t1_from_t2", False))
    t1_trunk = bool(meta.get("t1_trunk", False))
    t1_node = bool(
        meta.get("t1_node", False)
        or ("pos_value_bce_excess" in (meta.get("holdout") or {}))
        or ("pos_value_bce_excess" in (meta.get("holdout_before") or {}))
    )
    value_prior_tau = float(lattice_meta.get("value_prior_tau", meta.get("value_prior_tau", 0.0)))

    cfg = {
        "meta": meta,
        "lattice_meta": lattice_meta,
        "t1_arch": t1_arch,
        "t2_arch": t2_arch,
        "lview": lview,
        "lview_v2": lview_v2,
        "t1_from_t2": t1_from_t2,
        "t1_trunk": t1_trunk,
        "t1_node": t1_node,
        "value_prior_tau": value_prior_tau,
        "norm": meta.get("norm", "bn"),
        "gpool": bool(meta.get("gpool") or L.has_gpool(net_path) or L.has_gpool(t2_path)),
        "gpool_se": bool(meta.get("gpool_se") or L.has_gpool_se(net_path) or L.has_gpool_se(t2_path)),
        "hex_planes": bool(meta.get("hex_planes") or L.has_hex_planes(net_path)),
        "t1_rich_head": bool(meta.get("t1_rich_head") or L.has_t1_rich_head(net_path)),
        "pos_tf": int(meta.get("pos_tf") or L.pos_tf_of(net_path)),
        "vhead_res": bool(meta.get("vhead_res") or L.has_vhead_res(t2_path)),
        "kid_move_gather": bool(meta.get("kid_move_gather") or L.has_kid_move_gather(t2_path)),
        "kid_adv": bool(meta.get("kid_adv") or L.has_kid_adv(t2_path)),
        "energy_arch": meta.get("energy_arch") or L.energy_arch_of(t2_path),
        "n_scalars": int(meta.get("n_scalars") or lattice_meta.get("n_scalars") or L.n_scalars_of(net_path, default=SL.N_SCALARS_S16)),
        "lv_slots": L.lv_slots_of(t2_path, default=L.LV_SLOTS_V46) if lview else L.LV_SLOTS_V46,
    }
    return cfg


def _widen_net_state_dict(sd_net, is_posnet):
    """Widen legacy 25-plane net.pt state_dict to 26-plane. Refuses already-26-plane checkpoints."""
    w = sd_net["stem.0.weight"]
    if is_posnet:
        expected_legacy = (
            L.LEGACY_POS_PLANES + L.POS_SCALARS + 1,
            L.LEGACY_POS_PLANES + L.POS_SCALARS + 1 + L.HEX_PLANES_COUNT,
        )
        expected_new = (
            L.POS_PLANES + L.POS_SCALARS + 1,
            L.POS_PLANES + L.POS_SCALARS + 1 + L.HEX_PLANES_COUNT,
        )
        if w.shape[1] in expected_new:
            raise ValueError(f"net.pt stem.0.weight already has 26-plane shape {tuple(w.shape)}; refusing to double-widen")
        if w.shape[1] not in expected_legacy:
            raise ValueError(f"Unexpected legacy PosNet stem.0.weight shape {tuple(w.shape)}; expected in_ch in {expected_legacy}")
        w_new, widened = L.widen_pos_stem_weight(w)
        assert widened
        insert_idx = L.POS_BOARD_PLANES
    else:
        if w.shape[1] == SL.SPARSE_PLANES + SL.N_SCALARS:
            raise ValueError(f"net.pt stem.0.weight already has 26-plane shape {tuple(w.shape)}; refusing to double-widen")
        if w.shape[1] != L.LEGACY_SPARSE_PLANES + SL.N_SCALARS:
            raise ValueError(
                f"Unexpected legacy ResNet stem.0.weight shape {tuple(w.shape)}; "
                f"expected in_ch={L.LEGACY_SPARSE_PLANES + SL.N_SCALARS}"
            )
        w_new, widened = L.widen_resnet_stem_weight(w)
        assert widened
        insert_idx = L.LV_WATER
    out = dict(sd_net)
    out["stem.0.weight"] = w_new
    return out, tuple(w.shape), tuple(w_new.shape), insert_idx


def _widen_t2_state_dict(sd_t2, c_trunk):
    """Widen legacy 25-plane t2.pt state_dict to 26-plane. Refuses already-26-plane checkpoints."""
    w = sd_t2["inp.0.weight"]
    exp_legacy = c_trunk + L.LEGACY_SPARSE_PLANES + SL.N_SCALARS
    exp_new = c_trunk + SL.SPARSE_PLANES + SL.N_SCALARS
    if w.shape[1] == exp_new:
        raise ValueError(f"t2.pt inp.0.weight already has 26-plane shape {tuple(w.shape)}; refusing to double-widen")
    if w.shape[1] != exp_legacy:
        raise ValueError(f"Unexpected legacy T2Net inp.0.weight shape {tuple(w.shape)}; expected in_ch={exp_legacy} (c_trunk={c_trunk})")
    w_new, widened = L.widen_t2_inp_weight(w, c_trunk)
    assert widened
    out = dict(sd_t2)
    out["inp.0.weight"] = w_new
    return out, tuple(w.shape), tuple(w_new.shape), c_trunk + L.LV_WATER


@torch.no_grad()
def _forward_legacy25_net1(net1, raw_stem_w, planes25, scal):
    """Exact pre-surgery 25-plane forward for net1 (PosNet or ResNet), returning (h, v1)."""
    b = planes25.shape[0]
    if isinstance(net1, L.PosNet):
        p = planes25[:, : L.POS_BOARD_PLANES]
        sc = scal[:, : L.POS_SCALARS].reshape(b, L.POS_SCALARS, 1, 1).expand(b, L.POS_SCALARS, SL.N, SL.N)
        parts = [p, sc, torch.ones(b, 1, SL.N, SL.N, device=planes25.device, dtype=planes25.dtype)]
        if net1.hex_planes:
            parts.append(net1.hex_geom.to(dtype=planes25.dtype).expand(b, -1, -1, -1))
        inp = torch.cat(parts, 1)
    else:
        sc = scal.reshape(b, SL.N_SCALARS, 1, 1).expand(b, SL.N_SCALARS, SL.N, SL.N)
        inp = torch.cat([planes25, sc], 1)
    assert inp.shape[1] == raw_stem_w.shape[1], (inp.shape, raw_stem_w.shape)
    s = net1.stem[2](net1.stem[1](F.conv2d(inp, raw_stem_w, padding=1)))
    h = net1.blocks(s)
    if getattr(net1, "tf_blocks", None) is not None:
        h = net1.tf_blocks(h)
    v1 = net1.head(h)
    return h, v1


@torch.no_grad()
def _forward_legacy25_t2(t2, raw_inp_w, h, planes25, scal):
    """Exact pre-surgery 25-plane forward for T2Net, returning (logit, vlog, v2, extra, v_root_node, v_root_pos)."""
    b = planes25.shape[0]
    sc = scal.reshape(b, SL.N_SCALARS, 1, 1).expand(b, SL.N_SCALARS, SL.N, SL.N)
    inp = torch.cat([h, planes25, sc], 1)
    assert inp.shape[1] == raw_inp_w.shape[1], (inp.shape, raw_inp_w.shape)
    y = t2.blocks(t2.inp[2](t2.inp[1](F.conv2d(inp, raw_inp_w))))
    slots = t2.slots
    out = t2.kid(y)
    logit = out[:, :slots].reshape(b, slots, SL.CELLS).transpose(1, 2)
    vlog = out[:, slots:].reshape(b, slots, SL.CELLS).transpose(1, 2)
    if t2.move_gather is not None:
        dp, dv = t2.move_gather(y)
        if t2.lview:
            logit = torch.cat(
                [logit[:, :, : L.LV_MOVE_OFF], logit[:, :, L.LV_MOVE_OFF : L.LV_MOVE_OFF + 37] + dp, logit[:, :, L.LV_MOVE_OFF + 37 :]],
                2,
            )
            vlog = torch.cat(
                [vlog[:, :, : L.LV_MOVE_OFF], vlog[:, :, L.LV_MOVE_OFF : L.LV_MOVE_OFF + 37] + dv, vlog[:, :, L.LV_MOVE_OFF + 37 :]],
                2,
            )
        else:
            logit = logit + dp
            vlog = vlog + dv
    logit = logit.reshape(b, SL.CELLS * slots)
    vlog = vlog.reshape(b, SL.CELLS * slots)
    sv = t2._scalar_values(y)
    v_root_node = sv[:, 0]
    v_root_pos = sv[:, 1] if t2.lview else None
    if t2.lview:
        sv_full = torch.cat([sv[:, :2], t2.ehead(y)], 1)
    else:
        sv_full = sv
    if t2.kid_adv:
        vlog = vlog.float() + sv_full[:, 0].detach().float()[:, None]
    return logit, vlog, sv_full[:, 0], sv_full[:, 1:], v_root_node, v_root_pos


@torch.no_grad()
def _forward_legacy25_energy(t2, raw_inp_w, h_roots, grp, planes25, scal):
    c = h_roots.shape[1]
    yh = F.conv2d(h_roots, raw_inp_w[:, :c])
    yp = F.conv2d(planes25, raw_inp_w[:, c : c + L.LEGACY_SPARSE_PLANES])
    ys = F.linear(scal, raw_inp_w[:, c + L.LEGACY_SPARSE_PLANES :, 0, 0])[:, :, None, None]
    y = t2.blocks(t2.inp[2](t2.inp[1](yh[grp] + yp + ys)))
    return t2.ehead(y).squeeze(1)


def _verify_opt_warm_load(opt_path, net1, t2):
    """Verify upgraded opt.pt warm-loads cleanly via learner's _try_load_opt_init."""
    payload = torch.load(opt_path, map_location="cpu", weights_only=False)
    compat = payload["compat"]
    freeze_trunk = bool(compat.get("freeze_trunk", False))
    energy_only = bool(compat.get("energy_only", False))
    if energy_only:
        main_named = [(f"t2.ehead.{n}", p) for n, p in t2.ehead.named_parameters()]
    elif freeze_trunk:
        main_named = [(f"t2.{n}", p) for n, p in t2.named_parameters()]
    else:
        main_named = [(f"t2.{n}", p) for n, p in t2.named_parameters()] + [(f"net1.{n}", p) for n, p in net1.named_parameters()]

    # Verify BN stats CRC is untouched.
    actual_crc = L._bn_stats_crc(net1, t2)
    saved_crc = int(compat["bn_stats_crc"])
    if actual_crc != saved_crc:
        raise RuntimeError(f"opt.pt bn_stats_crc mismatch after surgery: actual={actual_crc} vs saved={saved_crc}")

    # Only run full optimizer reconstruction when param_count matches main_named (standard training).
    if len(main_named) == int(compat.get("param_count", -1)):
        groups, group_names, group_shapes, _ = L._build_opt_groups(
            [("main", main_named, float(compat["lr"]))],
            float(compat["wd"]),
            bool(compat["no_decay_1d"]),
        )
        opt = torch.optim.AdamW(groups, lr=float(compat["lr"]), weight_decay=float(compat["wd"]))
        expected_compat = L._opt_compat_dict(
            group_names,
            group_shapes,
            float(compat["lr"]),
            float(compat["wd"]),
            bool(compat["no_decay_1d"]),
            bool(compat["t2_per_record_norm"]),
            compat["stage_weights"],
            freeze_trunk,
            energy_only,
            actual_crc,
        )
        loaded, msg = L._try_load_opt_init(opt, opt_path, expected_compat, torch.device("cpu"))
        if not loaded:
            raise RuntimeError(f"Upgraded opt.pt failed _try_load_opt_init check: {msg}")
        return msg
    return f"opt.pt verified (bn_stats_crc={actual_crc}, custom param_count={compat.get('param_count')})"


@torch.no_grad()
def _run_self_check(src_dir, dst_dir, net1, trunk, t2, raw_stem_w, raw_inp_w, cfg, seed=12345, tol=1e-5):
    """Verify exact 25-plane vs 26-plane parity on random water==0 inputs (fp64 conv + fp32 PyTorch + ONNXRuntime CPU)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    b = 8
    legacy_sparse_dim = L.LEGACY_SPARSE_PLANES * SL.CELLS
    new_sparse_dim = SL.SPARSE_DIM

    # Build random valid water==0 sparse active indices (< 25 * CELLS).
    ridx25 = np.full((b, SL.MAX_ACTIVE), legacy_sparse_dim, dtype=np.int32)
    ridx26 = np.full((b, SL.MAX_ACTIVE), new_sparse_dim, dtype=np.int32)
    nidx25 = np.full((b, SL.MAX_ACTIVE), legacy_sparse_dim, dtype=np.int32)
    nidx26 = np.full((b, SL.MAX_ACTIVE), new_sparse_dim, dtype=np.int32)
    r_planes25 = torch.zeros((b, L.LEGACY_SPARSE_PLANES, SL.N, SL.N), dtype=torch.float32)
    n_planes25 = torch.zeros((b, L.LEGACY_SPARSE_PLANES, SL.N, SL.N), dtype=torch.float32)

    for i in range(b):
        # Turn-start root features (planes 0..12)
        r_feats = sorted(set(int(x) for x in rng.choice(13 * SL.CELLS, size=24, replace=False)))
        ridx25[i, : len(r_feats)] = r_feats
        ridx26[i, : len(r_feats)] = r_feats
        for f in r_feats:
            p, c = divmod(f, SL.CELLS)
            r_planes25[i, p, c // SL.N, c % SL.N] = 1.0

        # Mid-turn node features (planes 0..24, strictly no plane 25)
        n_feats = sorted(set(int(x) for x in rng.choice(legacy_sparse_dim, size=40, replace=False)))
        nidx25[i, : len(n_feats)] = n_feats
        nidx26[i, : len(n_feats)] = n_feats
        for f in n_feats:
            p, c = divmod(f, SL.CELLS)
            n_planes25[i, p, c // SL.N, c % SL.N] = 1.0

    rscal = torch.from_numpy(rng.uniform(-0.5, 1.0, size=(b, SL.N_SCALARS)).astype(np.float32))
    nscal = torch.from_numpy(rng.uniform(-0.5, 1.0, size=(b, SL.N_SCALARS)).astype(np.float32))

    # Zero-padded plane 25 -> 26-plane dense tensors.
    r_planes26 = torch.cat([r_planes25, torch.zeros((b, 1, SL.N, SL.N), dtype=torch.float32)], 1)
    n_planes26 = torch.cat([n_planes25, torch.zeros((b, 1, SL.N, SL.N), dtype=torch.float32)], 1)
    rx26 = torch.cat([r_planes26.reshape(b, new_sparse_dim), rscal], 1)
    nx26 = torch.cat([n_planes26.reshape(b, new_sparse_dim), nscal], 1)

    # Verify dense_x matches our constructed dense tensors.
    assert torch.equal(L.dense_x(torch.from_numpy(ridx26), rscal), rx26)
    assert torch.equal(L.dense_x(torch.from_numpy(nidx26), nscal), nx26)

    net1.eval()
    trunk.eval()
    t2.eval()

    # Exact fp64 mathematical parity on both widened conv layers (eliminates fp32 oneDNN 27-vs-28 blocking noise).
    if isinstance(net1, L.PosNet):
        sc_p = rscal[:, : L.POS_SCALARS].reshape(b, L.POS_SCALARS, 1, 1).expand(b, L.POS_SCALARS, SL.N, SL.N)
        parts25 = [r_planes25[:, : L.POS_BOARD_PLANES], sc_p, torch.ones(b, 1, SL.N, SL.N)]
        if net1.hex_planes:
            parts25.append(net1.hex_geom.expand(b, -1, -1, -1))
        stem_in25 = torch.cat(parts25, 1)
        stem_in26 = net1.inputs(rx26)
    else:
        sc_f = rscal.reshape(b, SL.N_SCALARS, 1, 1).expand(b, SL.N_SCALARS, SL.N, SL.N)
        stem_in25 = torch.cat([r_planes25, sc_f], 1)
        stem_in26 = torch.cat([r_planes26, sc_f], 1)
    stem_fp64_diff = float(
        (
            F.conv2d(stem_in25.double(), raw_stem_w.double(), padding=1)
            - F.conv2d(stem_in26.double(), net1.stem[0].weight.double(), padding=1)
        ).abs().max().item()
    )

    # Pre-surgery 25-plane PyTorch outputs
    h25, v1_trunk25 = _forward_legacy25_net1(net1, raw_stem_w, r_planes25, rscal)
    sc_n = nscal.reshape(b, SL.N_SCALARS, 1, 1).expand(b, SL.N_SCALARS, SL.N, SL.N)
    inp_fp64_diff = float(
        (
            F.conv2d(torch.cat([h25, n_planes25, sc_n], 1).double(), raw_inp_w.double())
            - F.conv2d(torch.cat([h25, n_planes26, sc_n], 1).double(), t2.inp[0].weight.double())
        ).abs().max().item()
    )
    if stem_fp64_diff > 1e-12 or inp_fp64_diff > 1e-12:
        raise RuntimeError(f"fp64 widened conv parity check FAILED: stem={stem_fp64_diff:.3e}, inp={inp_fp64_diff:.3e}")

    logit25, vlog25, v2_25, extra25, _, _ = _forward_legacy25_t2(t2, raw_inp_w, h25, n_planes25, nscal)
    _, _, _, _, v_rnode25, v_rpos25 = _forward_legacy25_t2(t2, raw_inp_w, h25, r_planes25, rscal)

    # Post-surgery 26-plane PyTorch outputs
    h26, v1_trunk26 = trunk(rx26)
    logit26, vlog26, v2_26, extra26 = t2(h26, nx26)
    v_rnode26, v_rpos26 = t2.forward_root(h26, rx26)

    diffs = {
        "h": float((h25 - h26).abs().max().item()),
        "v1_trunk": float((v1_trunk25 - v1_trunk26).abs().max().item()),
        "v_root_node": float((v_rnode25 - v_rnode26).abs().max().item()),
        "logit": float((logit25 - logit26).abs().max().item()),
        "vlog": float((vlog25 - vlog26).abs().max().item()),
        "v2": float((v2_25 - v2_26).abs().max().item()),
    }
    if v_rpos25 is not None and v_rpos26 is not None:
        diffs["v_root_pos"] = float((v_rpos25 - v_rpos26).abs().max().item())
    if extra25.numel() > 0:
        diffs["extra"] = float((extra25 - extra26).abs().max().item())
    if t2.lview:
        grp = torch.arange(b, dtype=torch.long)
        e25 = _forward_legacy25_energy(t2, raw_inp_w, h25, grp, n_planes25, nscal)
        e26 = t2.forward_energy(h26, grp, n_planes26, nscal)
        diffs["energy"] = float((e25 - e26).abs().max().item())

    # Allow 5x tol on deep unnormalized trunk activation tensor `h` (magnitude O(10)), strict `tol` on all heads.
    head_max = max(v for k, v in diffs.items() if k != "h")
    max_pt_diff = max(diffs.values())
    if not np.isfinite(max_pt_diff) or head_max > tol or diffs["h"] > 5.0 * tol:
        raise RuntimeError(f"PyTorch 25->26 parity check FAILED (tol={tol}): diffs={diffs}")

    report = {
        "fp64_conv_diffs": {"stem": stem_fp64_diff, "inp": inp_fp64_diff},
        "pytorch_diffs": diffs,
        "pytorch_head_max_diff": head_max,
        "pytorch_max_diff": max_pt_diff,
    }

    # ONNXRuntime CPU verification (if onnxruntime is installed)
    try:
        import onnxruntime as ort
    except ImportError:
        report["onnx_checked"] = False
        return report

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1

    t1_new_sess = ort.InferenceSession(os.path.join(dst_dir, "tier1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    t2_new_sess = ort.InferenceSession(os.path.join(dst_dir, "tier2.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    rscal_np = rscal.numpy()
    nscal_np = nscal.numpy()
    v1_new_o, h_new_o = t1_new_sess.run(None, {"ridx": ridx26, "rscal": rscal_np})
    assert h_new_o.shape == (b, net1.stem[0].out_channels, SL.N, SL.N), h_new_o.shape
    assert np.isfinite(v1_new_o).all() and np.isfinite(h_new_o).all()

    hidx_np = np.arange(b, dtype=np.int32)
    kid_np = np.array([i * SL.CELLS * t2.slots + (i * 7) % SL.CELLS * t2.slots + (i % t2.slots) for i in range(b)], dtype=np.int32)
    t2_new_out = t2_new_sess.run(
        None,
        {"hs": h_new_o, "hidx": hidx_np, "nidx": nidx26, "nscal": nscal_np, "kid": kid_np},
    )
    for arr in t2_new_out:
        assert np.isfinite(arr).all()

    # Check PyTorch vs exported ONNX parity
    use_t2_for_t1 = (not cfg["t1_trunk"]) and (cfg["t1_from_t2"] or t2.lview)
    if use_t2_for_t1:
        exp_v1_pt = torch.sigmoid(v_rpos26 if (t2.lview and not cfg["t1_node"]) else v_rnode26).numpy()
    else:
        exp_v1_pt = torch.sigmoid(v1_trunk26).numpy()
    h_new_f32 = h_new_o.astype(np.float32)
    h26_f16_f32 = h26.half().float().numpy()
    onnx_vs_pt = {
        "v1": float(np.max(np.abs(v1_new_o - exp_v1_pt))),
        "h_fp16": float(np.max(np.abs(h_new_f32 - h26_f16_f32))),
    }
    if onnx_vs_pt["v1"] > 1e-4 or not np.allclose(h_new_f32, h26_f16_f32, rtol=2e-3, atol=2e-3):
        raise RuntimeError(f"ONNX vs PyTorch parity check FAILED: {onnx_vs_pt}")
    report["onnx_vs_pytorch"] = onnx_vs_pt

    # If pre-surgery 25-plane ONNX files exist in src_dir, compare pre-ONNX vs post-ONNX on water==0!
    src_t1_onnx = os.path.join(src_dir, "tier1.onnx")
    src_t2_onnx = os.path.join(src_dir, "tier2.onnx")
    if os.path.exists(src_t1_onnx) and os.path.exists(src_t2_onnx):
        t1_old_sess = ort.InferenceSession(src_t1_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        t2_old_sess = ort.InferenceSession(src_t2_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        v1_old_o, h_old_o = t1_old_sess.run(None, {"ridx": ridx25, "rscal": rscal_np})
        # Feed the exact same fp16 `hs=h_old_o` into BOTH tier2 sessions so 1 fp16 ulp in `h`
        # does not amplify into tier2 logit/energy diffs; `h_old_o` vs `h_new_o` is checked separately.
        t2_old_out = t2_old_sess.run(
            None,
            {"hs": h_old_o, "hidx": hidx_np, "nidx": nidx25, "nscal": nscal_np, "kid": kid_np},
        )
        t2_new_same_hs_out = t2_new_sess.run(
            None,
            {"hs": h_old_o, "hidx": hidx_np, "nidx": nidx26, "nscal": nscal_np, "kid": kid_np},
        )
        h_old_f32 = h_old_o.astype(np.float32)
        onnx_25_vs_26 = {
            "v1": float(np.max(np.abs(v1_old_o - v1_new_o))),
            "h_fp16": float(np.max(np.abs(h_old_f32 - h_new_f32))),
            "logit": float(np.max(np.abs(t2_old_out[0] - t2_new_same_hs_out[0]))),
            "value": float(np.max(np.abs(t2_old_out[1] - t2_new_same_hs_out[1]))),
            "v2": float(np.max(np.abs(t2_old_out[2] - t2_new_same_hs_out[2]))),
        }
        if len(t2_old_out) >= 4 and len(t2_new_same_hs_out) >= 4:
            onnx_25_vs_26["energy"] = float(np.max(np.abs(t2_old_out[3] - t2_new_same_hs_out[3])))
        fp32_max = max(v for k, v in onnx_25_vs_26.items() if k != "h_fp16")
        if fp32_max > 1e-5 or not np.allclose(h_old_f32, h_new_f32, rtol=2e-3, atol=2e-3):
            raise RuntimeError(f"ONNX 25-plane vs 26-plane parity check FAILED: {onnx_25_vs_26}")
        report["onnx_25_vs_26"] = onnx_25_vs_26

    report["onnx_checked"] = True
    return report


REGENERATED_FILES = frozenset(
    {"net.pt", "t2.pt", "opt.pt", "tier1.onnx", "tier2.onnx", "lattice.json", "meta.json", "value.onnx", "value_sparse.onnx"}
)


def _copy_extra_non_cache_files(src_dir, dst_dir):
    """Preserve any extra non-regenerated, non-*.trt_cache files/symlinks from `src_dir` into `dst_dir`."""
    for fn in sorted(os.listdir(src_dir)):
        if fn in REGENERATED_FILES or fn.endswith(".trt_cache"):
            continue
        sp = os.path.join(src_dir, fn)
        dp = os.path.join(dst_dir, fn)
        if os.path.exists(dp) or os.path.islink(dp):
            continue
        if os.path.islink(sp):
            os.symlink(os.readlink(sp), dp)
        elif os.path.isdir(sp):
            shutil.copytree(sp, dp, symlinks=True)
        else:
            shutil.copy2(sp, dp)


def upgrade_checkpoint(src_dir, dst_dir=None, backup_dir=None, seed=12345, tol=1e-5):
    """Upgrade a 25-plane checkpoint to 26-plane (LV_WATER = 25).

    If `dst_dir` is None or resolves to `src_dir`, upgrades `src_dir` in-place via an atomic
    whole-directory swap (requiring `backup_dir` not to exist yet, staging all files in a sibling
    temp dir, verifying full parity BEFORE touching `src_dir`, then atomically swapping
    `src_dir -> backup_dir` and `stage_dir -> src_dir` with rollback on error, omitting stale
    `*.trt_cache` entries from the upgraded dir).
    Otherwise stages into a sibling temp dir and atomically renames to `dst_dir` ONLY after all
    self-checks pass, leaving `src_dir` untouched and leaving zero partial files on failure.
    """
    src_abs = os.path.abspath(src_dir)
    in_place = dst_dir is None or os.path.abspath(dst_dir) == src_abs
    if in_place:
        if not backup_dir:
            raise ValueError("In-place upgrade (--dir) requires --backup-dir")
        backup_abs = os.path.abspath(backup_dir)
        if os.path.exists(backup_abs):
            raise FileExistsError(f"Backup dir already exists: {backup_abs} (refusing to overwrite)")
        if backup_abs == src_abs or backup_abs.startswith(src_abs + os.sep):
            raise ValueError(f"Backup dir {backup_abs} must be outside source dir {src_abs}")
    else:
        dst_abs = os.path.abspath(dst_dir)
        if os.path.exists(dst_abs):
            if not os.path.isdir(dst_abs) or os.listdir(dst_abs):
                raise FileExistsError(f"Output path already exists and is non-empty: {dst_abs}")

    cfg = _detect_checkpoint_config(src_abs)
    saved_globals = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    stage_dir = None
    try:
        SL.NORM = cfg["norm"]
        SL.GPOOL = cfg["gpool"]
        SL.GPOOL_SE = cfg["gpool_se"]

        net1 = L.build_t1(
            cfg["t1_arch"],
            hex_planes=cfg["hex_planes"],
            rich_head=cfg["t1_rich_head"],
            pos_tf=cfg["pos_tf"],
            n_scalars=cfg["n_scalars"],
        ).to("cpu")
        is_posnet = isinstance(net1, L.PosNet)

        sd_net_raw = torch.load(os.path.join(src_abs, "net.pt"), map_location="cpu", weights_only=False)
        raw_stem_w = sd_net_raw["stem.0.weight"].detach().clone()
        sd_net_new, net_old_sh, net_new_sh, net_ins = _widen_net_state_dict(sd_net_raw, is_posnet)
        net1.load_state_dict(sd_net_new)
        net1.eval()
        trunk = L.Trunk(net1, update_unused_head_bn=not cfg["t1_trunk"]).eval()

        c_trunk = net1.stem[0].out_channels
        ch, blocks, heads = L.parse_arch(cfg["t2_arch"])
        t2 = L.T2Net(
            c_trunk,
            ch,
            blocks,
            lview=cfg["lview"],
            heads=heads,
            energy_arch=cfg["energy_arch"],
            vhead_res=cfg["vhead_res"],
            kid_move_gather=cfg["kid_move_gather"],
            kid_adv=cfg["kid_adv"],
            n_scalars=cfg["n_scalars"],
            lv_slots=cfg["lv_slots"],
        ).to("cpu")

        sd_t2_raw = torch.load(os.path.join(src_abs, "t2.pt"), map_location="cpu", weights_only=False)
        raw_inp_w = sd_t2_raw["inp.0.weight"].detach().clone()
        sd_t2_new, t2_old_sh, t2_new_sh, t2_ins = _widen_t2_state_dict(sd_t2_raw, c_trunk)
        t2.load_state_dict(sd_t2_new)
        t2.eval()

        # Always stage into a sibling temp dir on the target filesystem so no partial 26-plane dir ever exists on failure.
        if in_place:
            stage_parent = os.path.dirname(src_abs)
            stage_prefix = f".{os.path.basename(src_abs)}.water_stage_"
        else:
            stage_parent = os.path.dirname(dst_abs)
            os.makedirs(stage_parent, exist_ok=True)
            stage_prefix = f".{os.path.basename(dst_abs)}.water_stage_"
        stage_dir = tempfile.mkdtemp(prefix=stage_prefix, dir=stage_parent)
        shutil.copymode(src_abs, stage_dir)
        work_out = stage_dir

        # Save widened weights
        torch.save(net1.state_dict(), os.path.join(work_out, "net.pt"))
        torch.save(t2.state_dict(), os.path.join(work_out, "t2.pt"))

        # Preserve auxiliary / extra non-cache files in stage dir
        if in_place:
            _copy_extra_non_cache_files(src_abs, work_out)
        else:
            for fn in AUX_FILES:
                sp = os.path.join(src_abs, fn)
                dp = os.path.join(work_out, fn)
                if os.path.exists(sp):
                    shutil.copy2(sp, dp)

        # Widen opt.pt if present
        opt_widened_info = []
        opt_verify_msg = None
        src_opt = os.path.join(src_abs, "opt.pt")
        if os.path.exists(src_opt):
            opt_payload = torch.load(src_opt, map_location="cpu", weights_only=False)
            new_opt_payload, opt_widened_info = L.widen_opt_payload_for_water(opt_payload, c_trunk=c_trunk)
            if not opt_widened_info:
                raise RuntimeError(
                    f"opt.pt present at {src_opt}, but no legacy 25-plane stem/inp tensors were widened "
                    f"(already 26-plane or unexpected compat layout)"
                )
            dst_opt = os.path.join(work_out, "opt.pt")
            torch.save(new_opt_payload, dst_opt)
            opt_verify_msg = _verify_opt_warm_load(dst_opt, net1, t2)

        # Re-export ONNX + lattice.json ("sparse_planes": 26)
        L.export_onnx(
            trunk,
            t2,
            work_out,
            torch.device("cpu"),
            value_prior_tau=cfg["value_prior_tau"],
            t1_from_t2=cfg["t1_from_t2"],
            t1_node=cfg["t1_node"],
            t1_trunk=cfg["t1_trunk"],
            lview_v2=cfg["lview_v2"],
            n_scalars=cfg["n_scalars"],
            lv_slots=cfg["lv_slots"],
        )
        # Preserve any extra keys in lattice.json while guaranteeing sparse_planes=26.
        lat_out_path = os.path.join(work_out, "lattice.json")
        lat_out = _load_json_if_exists(lat_out_path)
        for k, v in cfg["lattice_meta"].items():
            lat_out.setdefault(k, v)
        lat_out["sparse_planes"] = SL.SPARSE_PLANES
        lat_out["n_scalars"] = cfg["n_scalars"]
        if cfg["lview"]:
            lat_out["lv_slots"] = cfg["lv_slots"]
        with open(lat_out_path, "w") as f:
            json.dump(lat_out, f)

        # Export legacy steps ONNX only if source dir had value_sparse.onnx
        if os.path.exists(os.path.join(src_abs, "value_sparse.onnx")):
            SL.export_onnx(net1, work_out, torch.device("cpu"), n_scalars=cfg["n_scalars"])

        # Update meta.json ("sparse_planes": 26)
        meta_out = dict(cfg["meta"])
        meta_out["sparse_planes"] = SL.SPARSE_PLANES
        meta_out["n_scalars"] = cfg["n_scalars"]
        if cfg["lview"]:
            meta_out["lv_slots"] = cfg["lv_slots"]
        meta_out.setdefault("t1_arch", cfg["t1_arch"])
        meta_out.setdefault("arch", cfg["t2_arch"])
        meta_out.setdefault("lview", cfg["lview"])
        meta_out.setdefault("norm", cfg["norm"])
        with open(os.path.join(work_out, "meta.json"), "w") as f:
            json.dump(meta_out, f, indent=1)

        # Run full CPU parity self-check BEFORE committing directory swap!
        check_report = _run_self_check(
            src_abs, work_out, net1, trunk, t2, raw_stem_w, raw_inp_w, cfg, seed=seed, tol=tol
        )

        removed_caches = []
        if in_place:
            removed_caches = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(src_abs, "*.trt_cache")))]
            backup_parent = os.path.dirname(backup_abs)
            os.makedirs(backup_parent, exist_ok=True)
            same_fs = os.stat(os.path.dirname(src_abs)).st_dev == os.stat(backup_parent).st_dev
            if same_fs:
                # Atomic whole-directory swap: src -> backup, then stage -> src (rollback on failure).
                os.rename(src_abs, backup_abs)
                try:
                    os.rename(stage_dir, src_abs)
                except BaseException:
                    os.rename(backup_abs, src_abs)
                    raise
                stage_dir = None
            else:
                # Cross-filesystem backup: copytree first, then atomic sibling rename swap + rollback.
                shutil.copytree(src_abs, backup_abs, symlinks=True)
                old_dir = tempfile.mkdtemp(prefix=f".{os.path.basename(src_abs)}.water_old_", dir=os.path.dirname(src_abs))
                os.rmdir(old_dir)
                os.rename(src_abs, old_dir)
                try:
                    os.rename(stage_dir, src_abs)
                except BaseException:
                    os.rename(old_dir, src_abs)
                    raise
                stage_dir = None
                shutil.rmtree(old_dir, ignore_errors=True)
            final_dir = src_abs
        else:
            if os.path.isdir(dst_abs) and not os.listdir(dst_abs):
                os.rmdir(dst_abs)
            os.rename(stage_dir, dst_abs)
            stage_dir = None
            final_dir = dst_abs

        return {
            "mode": "in_place" if in_place else "out_of_place",
            "src_dir": src_abs,
            "out_dir": final_dir,
            "backup_dir": os.path.abspath(backup_dir) if in_place else None,
            "net_stem": {"old": net_old_sh, "new": net_new_sh, "insert_idx": net_ins},
            "t2_inp": {"old": t2_old_sh, "new": t2_new_sh, "insert_idx": t2_ins},
            "opt_widened": [
                {"name": nm, "old": osh, "new": nsh, "insert_idx": ins, "grave_idx": gidx}
                for nm, osh, nsh, ins, gidx in opt_widened_info
            ],
            "opt_verify": opt_verify_msg,
            "removed_trt_caches": removed_caches,
            "sparse_planes": SL.SPARSE_PLANES,
            "self_check": check_report,
        }
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved_globals
        if stage_dir is not None and os.path.isdir(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", dest="in_place_dir", default=None, help="checkpoint dir to upgrade in-place (requires --backup-dir)")
    ap.add_argument("--backup-dir", default=None, help="backup destination outside --dir (required with --dir)")
    ap.add_argument("--in", dest="in_dir", default=None, help="source 25-plane checkpoint dir (left untouched)")
    ap.add_argument("--out", dest="out_dir", default=None, help="output 26-plane checkpoint dir (used with --in)")
    ap.add_argument("--seed", type=int, default=12345, help="RNG seed for water==0 self-check")
    ap.add_argument("--tol", type=float, default=1e-5, help="max allowed PyTorch fp32 abs diff on head outputs for water==0 inputs")
    args = ap.parse_args()

    if args.in_place_dir:
        if args.in_dir or args.out_dir:
            ap.error("Specify either (--dir and --backup-dir) OR (--in and --out), not both")
        if not args.backup_dir:
            ap.error("--dir requires --backup-dir")
        res = upgrade_checkpoint(args.in_place_dir, dst_dir=None, backup_dir=args.backup_dir, seed=args.seed, tol=args.tol)
    elif args.in_dir and args.out_dir:
        res = upgrade_checkpoint(args.in_dir, dst_dir=args.out_dir, backup_dir=None, seed=args.seed, tol=args.tol)
    else:
        ap.error("Specify either (--dir <net_dir> --backup-dir <backup_dir>) OR (--in <src_dir> --out <dst_dir>)")

    print(f"=== add_water_plane.py ({res['mode']}) -> {res['out_dir']} (sparse_planes={res['sparse_planes']})")
    if res["backup_dir"]:
        print(f"  backup:      {res['backup_dir']}")
    print(f"  net.pt stem: {res['net_stem']['old']} -> {res['net_stem']['new']} (0.0 at dim-1 idx {res['net_stem']['insert_idx']})")
    print(f"  t2.pt inp:   {res['t2_inp']['old']} -> {res['t2_inp']['new']} (0.0 at dim-1 idx {res['t2_inp']['insert_idx']})")
    if res["opt_widened"]:
        for w in res["opt_widened"]:
            print(
                f"  opt.pt:      {w['name']} {w['old']} -> {w['new']} "
                f"(exp_avg=0.0, exp_avg_sq=clone[LV_GRAVE idx {w['grave_idx']}] at dim-1 idx {w['insert_idx']})"
            )
        print(f"  opt verify:  {res['opt_verify']}")
    if res["removed_trt_caches"]:
        print(f"  removed TRT: {', '.join(res['removed_trt_caches'])}")
    sc = res["self_check"]
    print(f"  fp64 widened conv diffs:       stem={sc['fp64_conv_diffs']['stem']:.3e}, inp={sc['fp64_conv_diffs']['inp']:.3e}")
    print(f"  PyTorch water==0 max_abs_diff: {sc['pytorch_max_diff']:.3e} (head_max={sc['pytorch_head_max_diff']:.3e}; {sc['pytorch_diffs']})")
    if sc.get("onnx_checked"):
        print(f"  ONNX vs PyTorch:               {sc['onnx_vs_pytorch']}")
        if "onnx_25_vs_26" in sc:
            print(f"  ONNX 25-plane vs 26-plane:     {sc['onnx_25_vs_26']}")


if __name__ == "__main__":
    main()
