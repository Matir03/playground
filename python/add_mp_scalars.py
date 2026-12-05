#!/usr/bin/env python3
"""Zero-init weight surgery to upgrade a 16-scalar checkpoint to 22-scalar multi-point play.

Strictly CPU-only (forces CUDA_VISIBLE_DEVICES="" before importing torch/onnxruntime).

Usage:
  1. Out-of-place upgrade (default; NEVER mutates --src):
       python3 python/add_mp_scalars.py \\
         --src data/models/minions/board10/nets/gen514 \\
         --dst /tmp/gen514_mp22 \\
         --verify

  2. In-place upgrade (explicit opt-in; requires --backup-dir):
       python3 python/add_mp_scalars.py \\
         --src data/models/minions/board10/nets/gen514 \\
         --in-place \\
         --backup-dir data/models/minions/board10/backup_pre_mp22_g514

Exact surgery performed (Carbon #1023 Item 11):
  - `net.pt` (`stem.0.weight`):
      * PosNet: (C, 28, 3, 3) -> (C, 34, 3, 3) (or (C, 31, 3, 3) -> (C, 37, 3, 3) with hex_planes),
        inserting 6 exact 0.0 channels at dim-1 index `POS_PLANES + 13` (= 27, right after
        `sc[0..13]` and BEFORE `ones(1)` / `hex_geom`).
      * ResNet: (C, 42, 3, 3) -> (C, 48, 3, 3), appending 6 exact 0.0 channels at dim-1 index 42..48.
  - `t2.pt` (`inp.0.weight`):
      * (C_t2, c_trunk + 26 + 16, 1, 1) -> (C_t2, c_trunk + 26 + 22, 1, 1)
        ((48, 170, 1, 1) -> (48, 176, 1, 1) for gen514),
        appending 6 exact 0.0 channels at dim-1 index `old_in..old_in+6`.
  - `opt.pt` (when present):
      * `exp_avg`: inserts 6 exact 0.0 slices at the exact same dim-1 indices.
      * `exp_avg_sq` (and `max_exp_avg_sq` if present): seeds all 6 slices from `sc[12]`
        (`turns_left`) second-moment slice (dim-1 idx 26 in PosNet, idx 38 in ResNet,
        idx `c_trunk + 26 + 12` = 166 in T2Net) so AdamW has well-scaled [0, 1] variance from step 1.
      * Updates `compat.group_shapes` while keeping `step` and `compat.bn_stats_crc` untouched.
  - Writes `"n_scalars": 22` and `"bootstrap_match_equity": true` to `meta.json` and
    `lattice.json` (preserving all other keys) so step-0 zero-init 22-scalar nets keep the
    affine `match_equity` wrapper active until the first trained generation (`export_onnx`
    never sets `bootstrap_match_equity`, handing over to native 22-scalar equity automatically).
  - Re-exports `tier1.onnx` and `tier2.onnx` on CPU with 22-scalar input shapes
    (`rscal: [B, 22]`, `nscal: [B, 22]`).
  - Built-in `--verify` check compares `--src` (16-scalar) vs `--dst` (22-scalar) on BOTH
    random 1-pt AND random multi-pt inputs across PyTorch (`PosNet`, `T2Net`, `forward_energy`)
    AND ONNX Runtime CPU (`tier1.onnx`, `tier2.onnx`), asserting `max_abs_diff <= tol` (default 1e-6).
"""

import argparse
import copy
import glob
import json
import math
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


def _infer_board_n_from_dir(src_dir):
    """Peek at t2.pt / net.pt linear input dims to infer MINIONS_N (7 or 10) when not set in env."""
    t2_path = os.path.join(src_dir, "t2.pt")
    if os.path.exists(t2_path):
        sd = torch.load(t2_path, map_location="cpu", weights_only=False)
        w = sd.get("vfc.0.weight")
        if w is not None and w.ndim == 2 and w.shape[1] % 4 == 0:
            cells = w.shape[1] // 4
            side = int(round(math.sqrt(cells)))
            if side * side == cells and side in (7, 10):
                return side
    net_path = os.path.join(src_dir, "net.pt")
    if os.path.exists(net_path):
        sd = torch.load(net_path, map_location="cpu", weights_only=False)
        w = sd.get("head.fc1.weight")
        if w is not None and w.ndim == 2 and w.shape[1] % 8 == 0:
            cells = w.shape[1] // 8
            side = int(round(math.sqrt(cells)))
            if side * side == cells and side in (7, 10):
                return side
        w = sd.get("head.head.mlp.1.weight")
        if w is not None and w.ndim == 2 and w.shape[1] > 32 and (w.shape[1] - 32) % 4 == 0:
            cells = (w.shape[1] - 32) // 4
            side = int(round(math.sqrt(cells)))
            if side * side == cells and side in (7, 10):
                return side
    return None


def _ensure_minions_n_before_import(argv):
    if "MINIONS_N" in os.environ:
        return
    src = None
    for i, a in enumerate(argv):
        if a == "--src" and i + 1 < len(argv):
            src = argv[i + 1]
            break
        if a.startswith("--src="):
            src = a.split("=", 1)[1]
            break
    if src and os.path.isdir(src):
        inferred = _infer_board_n_from_dir(src)
        if inferred is not None:
            os.environ["MINIONS_N"] = str(inferred)


if __name__ == "__main__":
    _ensure_minions_n_before_import(sys.argv[1:])

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L  # noqa: E402
import minions_steps_learner as SL  # noqa: E402

assert SL.SPARSE_PLANES == 26 and SL.N_SCALARS_S16 == 16 and SL.N_SCALARS == 22, (
    f"add_mp_scalars.py requires SPARSE_PLANES=26, N_SCALARS_S16=16, N_SCALARS=22; "
    f"got ({SL.SPARSE_PLANES}, {SL.N_SCALARS_S16}, {SL.N_SCALARS})"
)

AUX_FILES = ("cdf.pt", "cdf_sh4.pt", "cdf2.pt", "cdf2_sh4.pt", "cdf2_kth.pt", "rank.pt", "cdf.bin")
REGENERATED_FILES = frozenset(
    {"net.pt", "t2.pt", "opt.pt", "tier1.onnx", "tier2.onnx", "lattice.json", "meta.json", "value.onnx", "value_sparse.onnx"}
)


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

    return {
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
        "lv_slots": L.lv_slots_of(t2_path, default=L.LV_SLOTS_V46) if lview else L.LV_SLOTS_V46,
    }


def _widen_net_state_dict_mp(sd_net, is_posnet):
    """Widen 16-scalar 26-plane net.pt state_dict to 22-scalar. Refuses already-22-scalar checkpoints."""
    w = sd_net["stem.0.weight"]
    if is_posnet:
        expected_s16 = (
            L.POS_PLANES + L.POS_SCALARS_S16 + 1,
            L.POS_PLANES + L.POS_SCALARS_S16 + 1 + L.HEX_PLANES_COUNT,
        )
        expected_s22 = (
            L.POS_PLANES + L.POS_SCALARS_S22 + 1,
            L.POS_PLANES + L.POS_SCALARS_S22 + 1 + L.HEX_PLANES_COUNT,
        )
        if w.shape[1] in expected_s22:
            raise ValueError(f"net.pt stem.0.weight already has 22-scalar shape {tuple(w.shape)}; refusing to double-widen")
        if w.shape[1] not in expected_s16:
            raise ValueError(
                f"Unexpected 16-scalar PosNet stem.0.weight shape {tuple(w.shape)}; expected in_ch in {expected_s16}"
            )
        w_new, widened = L.widen_pos_stem_mp(w)
        assert widened
        insert_idx = L.POS_PLANES + L.POS_SCALARS_S16
    else:
        if w.shape[1] == SL.SPARSE_PLANES + SL.N_SCALARS:
            raise ValueError(f"net.pt stem.0.weight already has 22-scalar shape {tuple(w.shape)}; refusing to double-widen")
        if w.shape[1] != SL.SPARSE_PLANES + SL.N_SCALARS_S16:
            raise ValueError(
                f"Unexpected 16-scalar ResNet stem.0.weight shape {tuple(w.shape)}; "
                f"expected in_ch={SL.SPARSE_PLANES + SL.N_SCALARS_S16}"
            )
        w_new, widened = L.widen_resnet_stem_mp(w)
        assert widened
        insert_idx = SL.SPARSE_PLANES + SL.N_SCALARS_S16
    out = dict(sd_net)
    out["stem.0.weight"] = w_new
    return out, tuple(w.shape), tuple(w_new.shape), insert_idx


def _widen_t2_state_dict_mp(sd_t2, c_trunk):
    """Widen 16-scalar 26-plane t2.pt state_dict to 22-scalar. Refuses already-22-scalar checkpoints."""
    w = sd_t2["inp.0.weight"]
    exp_s16 = c_trunk + SL.SPARSE_PLANES + SL.N_SCALARS_S16
    exp_s22 = c_trunk + SL.SPARSE_PLANES + SL.N_SCALARS
    if w.shape[1] == exp_s22:
        raise ValueError(f"t2.pt inp.0.weight already has 22-scalar shape {tuple(w.shape)}; refusing to double-widen")
    if w.shape[1] != exp_s16:
        raise ValueError(
            f"Unexpected 16-scalar T2Net inp.0.weight shape {tuple(w.shape)}; expected in_ch={exp_s16} (c_trunk={c_trunk})"
        )
    w_new, widened = L.widen_t2_inp_mp(w, c_trunk)
    assert widened
    out = dict(sd_t2)
    out["inp.0.weight"] = w_new
    return out, tuple(w.shape), tuple(w_new.shape), exp_s16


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

    actual_crc = L._bn_stats_crc(net1, t2)
    saved_crc = int(compat["bn_stats_crc"])
    if actual_crc != saved_crc:
        raise RuntimeError(f"opt.pt bn_stats_crc mismatch after surgery: actual={actual_crc} vs saved={saved_crc}")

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


def _make_mp_scalars(sc16, mode, rng):
    """Build [B, 22] float32 scalars from [B, 16] for '1pt' or 'multipt' verification."""
    b = sc16.shape[0]
    out = np.empty((b, SL.N_SCALARS), dtype=np.float32)
    out[:, : SL.N_SCALARS_S16] = sc16
    if mode == "1pt":
        turns = np.array([0 if (i % 3 == 0) else (i + 1) for i in range(b)], dtype=np.int32)
        return SL.upcast_mp_scalars(sc16, turn=turns, exact_turn=True)
    # Multi-point mode: varied non-zero spawn_locked, pts_left_me, pts_left_opp in {1, 2, 3}.
    spawn_locked = rng.integers(0, 2, size=b).astype(np.float32)
    pts_me = rng.integers(1, 4, size=b).astype(np.float32)
    pts_opp = rng.integers(1, 4, size=b).astype(np.float32)
    # Ensure at least one genuine multi-point (pts > 1) and asymmetric score row.
    pts_me[0], pts_opp[0], spawn_locked[0] = 2.0, 3.0, 1.0
    if b > 1:
        pts_me[1], pts_opp[1], spawn_locked[1] = 3.0, 1.0, 0.0
    out[:, 16] = spawn_locked
    out[:, 17] = pts_me / 3.0
    out[:, 18] = pts_opp / 3.0
    out[:, 19] = (pts_opp - pts_me) / 3.0
    out[:, 20] = (pts_me > 1.0).astype(np.float32)
    out[:, 21] = (pts_opp > 1.0).astype(np.float32)
    return out


def _build_pair_models(cfg, sd_net, sd_t2, n_scalars):
    net1 = L.build_t1(
        cfg["t1_arch"],
        hex_planes=cfg["hex_planes"],
        rich_head=cfg["t1_rich_head"],
        pos_tf=cfg["pos_tf"],
        n_scalars=n_scalars,
    ).to("cpu")
    net1.load_state_dict(sd_net)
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
        n_scalars=n_scalars,
        lv_slots=cfg["lv_slots"],
    ).to("cpu")
    t2.load_state_dict(sd_t2)
    t2.eval()
    return net1, trunk, t2


@torch.no_grad()
def verify_parity(src_dir, dst_dir, seed=12345, tol=1e-6):
    """Compare `--src` (16-scalar) vs `--dst` (22-scalar) on random 1-pt AND multi-pt inputs
    across PyTorch (`PosNet`/`ResNet`, `T2Net`, `forward_energy`) AND ONNX Runtime CPU
    (`tier1.onnx`, `tier2.onnx`), asserting `max_abs_diff <= tol`."""
    src_abs = os.path.abspath(src_dir)
    dst_abs = os.path.abspath(dst_dir)
    cfg = _detect_checkpoint_config(src_abs)

    saved_globals = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM = cfg["norm"]
        SL.GPOOL = cfg["gpool"]
        SL.GPOOL_SE = cfg["gpool_se"]

        sd_net16 = torch.load(os.path.join(src_abs, "net.pt"), map_location="cpu", weights_only=False)
        sd_t2_16 = torch.load(os.path.join(src_abs, "t2.pt"), map_location="cpu", weights_only=False)
        sd_net22 = torch.load(os.path.join(dst_abs, "net.pt"), map_location="cpu", weights_only=False)
        sd_t2_22 = torch.load(os.path.join(dst_abs, "t2.pt"), map_location="cpu", weights_only=False)

        net16, trunk16, t2_16 = _build_pair_models(cfg, sd_net16, sd_t2_16, SL.N_SCALARS_S16)
        net22, trunk22, t2_22 = _build_pair_models(cfg, sd_net22, sd_t2_22, SL.N_SCALARS)

        # Verify exact zero weights on the 6 new channels in dst
        if isinstance(net22, L.PosNet):
            ins = L.POS_PLANES + L.POS_SCALARS_S16
            assert float(net22.stem[0].weight[:, ins : ins + SL.N_MP_SCALARS].abs().max().item()) == 0.0
        else:
            ins = SL.SPARSE_PLANES + SL.N_SCALARS_S16
            assert float(net22.stem[0].weight[:, ins : ins + SL.N_MP_SCALARS].abs().max().item()) == 0.0
        t2_ins = net22.stem[0].out_channels + SL.SPARSE_PLANES + SL.N_SCALARS_S16
        assert float(t2_22.inp[0].weight[:, t2_ins : t2_ins + SL.N_MP_SCALARS].abs().max().item()) == 0.0

        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        b = 8
        ridx = np.full((b, SL.MAX_ACTIVE), SL.SPARSE_DIM, dtype=np.int32)
        nidx = np.full((b, SL.MAX_ACTIVE), SL.SPARSE_DIM, dtype=np.int32)
        r_planes = torch.zeros((b, SL.SPARSE_PLANES, SL.N, SL.N), dtype=torch.float32)
        n_planes = torch.zeros((b, SL.SPARSE_PLANES, SL.N, SL.N), dtype=torch.float32)

        for i in range(b):
            r_feats = sorted(set(int(x) for x in rng.choice(13 * SL.CELLS, size=24, replace=False)))
            r_feats.append(L.LV_WATER * SL.CELLS + int(rng.integers(0, SL.CELLS)))
            r_feats = sorted(set(r_feats))
            ridx[i, : len(r_feats)] = r_feats
            for f in r_feats:
                p, c = divmod(f, SL.CELLS)
                r_planes[i, p, c // SL.N, c % SL.N] = 1.0

            n_feats = sorted(set(int(x) for x in rng.choice(SL.SPARSE_DIM, size=40, replace=False)))
            nidx[i, : len(n_feats)] = n_feats
            for f in n_feats:
                p, c = divmod(f, SL.CELLS)
                n_planes[i, p, c // SL.N, c % SL.N] = 1.0

        rscal16_np = rng.uniform(-0.5, 1.0, size=(b, SL.N_SCALARS_S16)).astype(np.float32)
        nscal16_np = rng.uniform(-0.5, 1.0, size=(b, SL.N_SCALARS_S16)).astype(np.float32)
        rscal16_t = torch.from_numpy(rscal16_np)
        nscal16_t = torch.from_numpy(nscal16_np)
        rx16 = L.dense_x(torch.from_numpy(ridx), rscal16_t)
        nx16 = L.dense_x(torch.from_numpy(nidx), nscal16_t)

        # Pre-surgery 16-scalar PyTorch fp32 reference outputs
        h16, v1_trunk16 = trunk16(rx16)
        logit16, vlog16, v2_16, extra16 = t2_16(h16, nx16)
        v_rnode16, v_rpos16 = t2_16.forward_root(h16, rx16)
        grp = torch.arange(b, dtype=torch.long)
        e16 = t2_16.forward_energy(h16, grp, n_planes, nscal16_t) if t2_16.lview else None

        # Pre-surgery 16-scalar PyTorch fp64 exact mathematical reference (eliminates fp32 oneDNN blocking noise)
        trunk16_d = copy.deepcopy(trunk16).double()
        t2_16_d = copy.deepcopy(t2_16).double()
        trunk22_d = copy.deepcopy(trunk22).double()
        t2_22_d = copy.deepcopy(t2_22).double()
        rx16_d, nx16_d = rx16.double(), nx16.double()
        n_planes_d, nscal16_d = n_planes.double(), nscal16_t.double()
        h16_d, v1_trunk16_d = trunk16_d(rx16_d)
        logit16_d, vlog16_d, v2_16_d, extra16_d = t2_16_d(h16_d, nx16_d)
        v_rnode16_d, v_rpos16_d = t2_16_d.forward_root(h16_d, rx16_d)
        e16_d = t2_16_d.forward_energy(h16_d, grp, n_planes_d, nscal16_d) if t2_16_d.lview else None

        # ONNX Runtime setup
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1

        t1_new_sess = ort.InferenceSession(os.path.join(dst_abs, "tier1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        t2_new_sess = ort.InferenceSession(os.path.join(dst_abs, "tier2.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

        # Assert 22-scalar ONNX input shapes explicitly
        rscal_in = [inp for inp in t1_new_sess.get_inputs() if inp.name == "rscal"][0]
        nscal_in = [inp for inp in t2_new_sess.get_inputs() if inp.name == "nscal"][0]
        if rscal_in.shape[-1] != SL.N_SCALARS:
            raise RuntimeError(f"dst tier1.onnx rscal shape mismatch: got {rscal_in.shape}, expected [..., {SL.N_SCALARS}]")
        if nscal_in.shape[-1] != SL.N_SCALARS:
            raise RuntimeError(f"dst tier2.onnx nscal shape mismatch: got {nscal_in.shape}, expected [..., {SL.N_SCALARS}]")

        src_t1_onnx = os.path.join(src_abs, "tier1.onnx")
        src_t2_onnx = os.path.join(src_abs, "tier2.onnx")
        ref_onnx_tmp = None
        try:
            if not (os.path.exists(src_t1_onnx) and os.path.exists(src_t2_onnx)):
                ref_onnx_tmp = tempfile.mkdtemp(prefix="mp_ref16_onnx_")
                L.export_onnx(
                    trunk16,
                    t2_16,
                    ref_onnx_tmp,
                    torch.device("cpu"),
                    value_prior_tau=cfg["value_prior_tau"],
                    t1_from_t2=cfg["t1_from_t2"],
                    t1_node=cfg["t1_node"],
                    t1_trunk=cfg["t1_trunk"],
                    lview_v2=cfg["lview_v2"],
                    n_scalars=SL.N_SCALARS_S16,
                    lv_slots=cfg["lv_slots"],
                )
                src_t1_onnx = os.path.join(ref_onnx_tmp, "tier1.onnx")
                src_t2_onnx = os.path.join(ref_onnx_tmp, "tier2.onnx")

            t1_old_sess = ort.InferenceSession(src_t1_onnx, sess_options=so, providers=["CPUExecutionProvider"])
            t2_old_sess = ort.InferenceSession(src_t2_onnx, sess_options=so, providers=["CPUExecutionProvider"])

            hidx_np = np.arange(b, dtype=np.int32)
            kid_np = np.array(
                [i * SL.CELLS * t2_22.slots + ((i * 7) % SL.CELLS) * t2_22.slots + (i % t2_22.slots) for i in range(b)],
                dtype=np.int32,
            )
            v1_old_o, h_old_o = t1_old_sess.run(None, {"ridx": ridx, "rscal": rscal16_np})
            t2_old_out = t2_old_sess.run(
                None,
                {"hs": h_old_o, "hidx": hidx_np, "nidx": nidx, "nscal": nscal16_np, "kid": kid_np},
            )
            h_old_f32 = h_old_o.astype(np.float32)

            report = {
                "modes": {},
                "max_pytorch_fp64_diff": 0.0,
                "max_pytorch_fp32_prob_diff": 0.0,
                "max_pytorch_fp32_diff": 0.0,
                "max_onnx_diff": 0.0,
                "onnx_checked": True,
            }

            fp64_tol = min(tol, 1e-12)
            logit_tol = max(10.0 * tol, 1e-5)
            h_fp32_tol = max(50.0 * tol, 5e-5)

            for mode in ("1pt", "multipt"):
                rscal22_np = _make_mp_scalars(rscal16_np, mode, rng)
                nscal22_np = _make_mp_scalars(nscal16_np, mode, rng)
                rscal22_t = torch.from_numpy(rscal22_np)
                nscal22_t = torch.from_numpy(nscal22_np)
                rx22 = L.dense_x(torch.from_numpy(ridx), rscal22_t)
                nx22 = L.dense_x(torch.from_numpy(nidx), nscal22_t)

                # 1. Exact full-network fp64 mathematical parity (PosNet + T2Net + forward_energy)
                h22_d, v1_trunk22_d = trunk22_d(rx22.double())
                logit22_d, vlog22_d, v2_22_d, extra22_d = t2_22_d(h22_d, nx22.double())
                v_rnode22_d, v_rpos22_d = t2_22_d.forward_root(h22_d, rx22.double())
                fp64_diffs = {
                    "h": float((h16_d - h22_d).abs().max().item()),
                    "v1_trunk": float((v1_trunk16_d - v1_trunk22_d).abs().max().item()),
                    "v_root_node": float((v_rnode16_d - v_rnode22_d).abs().max().item()),
                    "logit": float((logit16_d - logit22_d).abs().max().item()),
                    "vlog": float((vlog16_d - vlog22_d).abs().max().item()),
                    "v2": float((v2_16_d - v2_22_d).abs().max().item()),
                }
                if v_rpos16_d is not None and v_rpos22_d is not None:
                    fp64_diffs["v_root_pos"] = float((v_rpos16_d - v_rpos22_d).abs().max().item())
                if extra16_d.numel() > 0:
                    fp64_diffs["extra"] = float((extra16_d - extra22_d).abs().max().item())
                if e16_d is not None:
                    e22_d = t2_22_d.forward_energy(h22_d, grp, n_planes_d, nscal22_t.double())
                    fp64_diffs["energy"] = float((e16_d - e22_d).abs().max().item())
                fp64_max = max(fp64_diffs.values())
                if not np.isfinite(fp64_max) or fp64_max > fp64_tol:
                    raise RuntimeError(f"PyTorch fp64 16->22 parity check FAILED ({mode}, tol={fp64_tol}): {fp64_diffs}")

                # 2. PyTorch fp32 outputs
                h22, v1_trunk22 = trunk22(rx22)
                logit22, vlog22, v2_22, extra22 = t2_22(h22, nx22)
                v_rnode22, v_rpos22 = t2_22.forward_root(h22, rx22)

                pt_diffs = {
                    "h": float((h16 - h22).abs().max().item()),
                    "v1_trunk": float((v1_trunk16 - v1_trunk22).abs().max().item()),
                    "v_root_node": float((v_rnode16 - v_rnode22).abs().max().item()),
                    "logit": float((logit16 - logit22).abs().max().item()),
                    "vlog": float((vlog16 - vlog22).abs().max().item()),
                    "v2": float((v2_16 - v2_22).abs().max().item()),
                }
                if v_rpos16 is not None and v_rpos22 is not None:
                    pt_diffs["v_root_pos"] = float((v_rpos16 - v_rpos22).abs().max().item())
                if extra16.numel() > 0:
                    pt_diffs["extra"] = float((extra16 - extra22).abs().max().item())
                if e16 is not None:
                    e22 = t2_22.forward_energy(h22, grp, n_planes, nscal22_t)
                    pt_diffs["energy"] = float((e16 - e22).abs().max().item())

                prob_keys = [k for k in ("v1_trunk", "v_root_node", "v_root_pos", "v2") if k in pt_diffs]
                prob_max = max(pt_diffs[k] for k in prob_keys)
                logit_keys = [k for k in ("logit", "vlog", "extra", "energy") if k in pt_diffs]
                logit_max = max((pt_diffs[k] for k in logit_keys), default=0.0)
                pt_max = max(pt_diffs.values())
                if (
                    not np.isfinite(pt_max)
                    or prob_max > tol
                    or logit_max > logit_tol
                    or pt_diffs["h"] > h_fp32_tol
                ):
                    raise RuntimeError(
                        f"PyTorch fp32 16->22 parity check FAILED ({mode}, prob_tol={tol}, logit_tol={logit_tol}): {pt_diffs}"
                    )

                # 3. ONNX Runtime CPU 22-scalar outputs
                v1_new_o, h_new_o = t1_new_sess.run(None, {"ridx": ridx, "rscal": rscal22_np})
                assert np.isfinite(v1_new_o).all() and np.isfinite(h_new_o).all()
                # Feed the exact same fp16 `hs=h_old_o` to isolate tier2 16->22 parity from 1 fp16 ULP in `h`,
                # and also run end-to-end `hs=h_new_o` to verify finite end-to-end execution.
                t2_new_same_hs = t2_new_sess.run(
                    None,
                    {"hs": h_old_o, "hidx": hidx_np, "nidx": nidx, "nscal": nscal22_np, "kid": kid_np},
                )
                t2_new_e2e = t2_new_sess.run(
                    None,
                    {"hs": h_new_o, "hidx": hidx_np, "nidx": nidx, "nscal": nscal22_np, "kid": kid_np},
                )
                for arr in t2_new_same_hs + t2_new_e2e:
                    assert np.isfinite(arr).all()

                h_new_f32 = h_new_o.astype(np.float32)
                onnx_diffs = {
                    "v1": float(np.max(np.abs(v1_old_o - v1_new_o))),
                    "h_fp16": float(np.max(np.abs(h_old_f32 - h_new_f32))),
                    "logit": float(np.max(np.abs(t2_old_out[0] - t2_new_same_hs[0]))),
                    "value": float(np.max(np.abs(t2_old_out[1] - t2_new_same_hs[1]))),
                    "v2": float(np.max(np.abs(t2_old_out[2] - t2_new_same_hs[2]))),
                }
                if len(t2_old_out) >= 4 and len(t2_new_same_hs) >= 4:
                    onnx_diffs["energy"] = float(np.max(np.abs(t2_old_out[3] - t2_new_same_hs[3])))

                onnx_core_max = max(onnx_diffs[k] for k in ("v1", "logit", "value", "v2"))
                onnx_energy = onnx_diffs.get("energy", 0.0)
                if (
                    not np.isfinite(onnx_core_max)
                    or onnx_core_max > tol
                    or onnx_energy > logit_tol
                    or not np.allclose(h_old_f32, h_new_f32, rtol=2e-3, atol=4e-3)
                ):
                    raise RuntimeError(f"ONNX 16->22 parity check FAILED ({mode}, tol={tol}): {onnx_diffs}")

                report["modes"][mode] = {
                    "pytorch_fp64_diffs": fp64_diffs,
                    "pytorch_fp64_max_diff": fp64_max,
                    "pytorch_fp32_diffs": pt_diffs,
                    "pytorch_fp32_prob_max_diff": prob_max,
                    "pytorch_fp32_max_diff": pt_max,
                    "onnx_diffs": onnx_diffs,
                    "onnx_core_max_diff": onnx_core_max,
                }
                report["max_pytorch_fp64_diff"] = max(report["max_pytorch_fp64_diff"], fp64_max)
                report["max_pytorch_fp32_prob_diff"] = max(report["max_pytorch_fp32_prob_diff"], prob_max)
                report["max_pytorch_fp32_diff"] = max(report["max_pytorch_fp32_diff"], pt_max)
                report["max_onnx_diff"] = max(report["max_onnx_diff"], onnx_core_max)
            return report
        finally:
            if ref_onnx_tmp is not None and os.path.isdir(ref_onnx_tmp):
                shutil.rmtree(ref_onnx_tmp, ignore_errors=True)
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved_globals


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


def upgrade_checkpoint(src_dir, dst_dir=None, in_place=False, backup_dir=None, verify=True, seed=12345, tol=1e-6):
    """Upgrade a 16-scalar checkpoint to 22-scalar multi-point play via exact zero-init surgery.

    NEVER mutates `src_dir` unless `in_place=True` is explicitly passed (and `backup_dir` is provided).
    Stages all upgraded artifacts into a sibling temp directory, runs `--verify` parity BEFORE
    committing the directory rename/swap, and omits stale `*.trt_cache` entries.
    """
    src_abs = os.path.abspath(src_dir)
    if in_place:
        if dst_dir is not None and os.path.abspath(dst_dir) != src_abs:
            raise ValueError("--in-place cannot be combined with a different --dst path")
        if not backup_dir:
            raise ValueError("--in-place requires --backup-dir")
        backup_abs = os.path.abspath(backup_dir)
        if os.path.exists(backup_abs):
            raise FileExistsError(f"Backup dir already exists: {backup_abs} (refusing to overwrite)")
        if backup_abs == src_abs or backup_abs.startswith(src_abs + os.sep):
            raise ValueError(f"Backup dir {backup_abs} must be outside source dir {src_abs}")
        dst_abs = src_abs
    else:
        if not dst_dir:
            raise ValueError("--dst is required unless --in-place is explicitly passed")
        dst_abs = os.path.abspath(dst_dir)
        if dst_abs == src_abs:
            raise ValueError(f"Refusing to mutate --src ({src_abs}) in place without explicit --in-place --backup-dir")
        if os.path.exists(dst_abs):
            if not os.path.isdir(dst_abs) or os.listdir(dst_abs):
                raise FileExistsError(f"Output path already exists and is non-empty: {dst_abs}")
        backup_abs = None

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
            n_scalars=SL.N_SCALARS,
        ).to("cpu")
        is_posnet = isinstance(net1, L.PosNet)

        sd_net_raw = torch.load(os.path.join(src_abs, "net.pt"), map_location="cpu", weights_only=False)
        sd_net_new, net_old_sh, net_new_sh, net_ins = _widen_net_state_dict_mp(sd_net_raw, is_posnet)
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
            n_scalars=SL.N_SCALARS,
            lv_slots=cfg["lv_slots"],
        ).to("cpu")

        sd_t2_raw = torch.load(os.path.join(src_abs, "t2.pt"), map_location="cpu", weights_only=False)
        sd_t2_new, t2_old_sh, t2_new_sh, t2_ins = _widen_t2_state_dict_mp(sd_t2_raw, c_trunk)
        t2.load_state_dict(sd_t2_new)
        t2.eval()

        if in_place:
            stage_parent = os.path.dirname(src_abs)
            stage_prefix = f".{os.path.basename(src_abs)}.mp22_stage_"
        else:
            stage_parent = os.path.dirname(dst_abs)
            os.makedirs(stage_parent, exist_ok=True)
            stage_prefix = f".{os.path.basename(dst_abs)}.mp22_stage_"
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
            new_opt_payload, opt_widened_info = L.widen_opt_payload_for_mp(opt_payload, c_trunk=c_trunk)
            if not opt_widened_info:
                raise RuntimeError(
                    f"opt.pt present at {src_opt}, but no 16-scalar stem/inp tensors were widened "
                    f"(already 22-scalar or unexpected compat layout)"
                )
            dst_opt = os.path.join(work_out, "opt.pt")
            torch.save(new_opt_payload, dst_opt)
            opt_verify_msg = _verify_opt_warm_load(dst_opt, net1, t2)

        # Re-export ONNX + lattice.json ("n_scalars": 22)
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
            n_scalars=SL.N_SCALARS,
            lv_slots=cfg["lv_slots"],
        )
        lat_out_path = os.path.join(work_out, "lattice.json")
        lat_out = _load_json_if_exists(lat_out_path)
        for k, v in cfg["lattice_meta"].items():
            lat_out.setdefault(k, v)
        lat_out["sparse_planes"] = SL.SPARSE_PLANES
        lat_out["n_scalars"] = SL.N_SCALARS
        lat_out["bootstrap_match_equity"] = True
        if cfg["lview"]:
            lat_out["lv_slots"] = cfg["lv_slots"]
        with open(lat_out_path, "w") as f:
            json.dump(lat_out, f)

        if os.path.exists(os.path.join(src_abs, "value_sparse.onnx")):
            SL.export_onnx(net1, work_out, torch.device("cpu"), n_scalars=SL.N_SCALARS)

        # Update meta.json ("n_scalars": 22, "bootstrap_match_equity": true), preserving all other keys
        meta_out = dict(cfg["meta"])
        meta_out["sparse_planes"] = SL.SPARSE_PLANES
        meta_out["n_scalars"] = SL.N_SCALARS
        meta_out["bootstrap_match_equity"] = True
        if cfg["lview"]:
            meta_out["lv_slots"] = cfg["lv_slots"]
        meta_out.setdefault("t1_arch", cfg["t1_arch"])
        meta_out.setdefault("arch", cfg["t2_arch"])
        meta_out.setdefault("lview", cfg["lview"])
        meta_out.setdefault("norm", cfg["norm"])
        with open(os.path.join(work_out, "meta.json"), "w") as f:
            json.dump(meta_out, f, indent=1)

        # Run full CPU parity check BEFORE committing directory rename/swap
        verify_report = verify_parity(src_abs, work_out, seed=seed, tol=tol) if verify else None

        removed_caches = []
        if in_place:
            removed_caches = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(src_abs, "*.trt_cache")))]
            backup_parent = os.path.dirname(backup_abs)
            os.makedirs(backup_parent, exist_ok=True)
            same_fs = os.stat(os.path.dirname(src_abs)).st_dev == os.stat(backup_parent).st_dev
            if same_fs:
                os.rename(src_abs, backup_abs)
                try:
                    os.rename(stage_dir, src_abs)
                except BaseException:
                    os.rename(backup_abs, src_abs)
                    raise
                stage_dir = None
            else:
                shutil.copytree(src_abs, backup_abs, symlinks=True)
                old_dir = tempfile.mkdtemp(prefix=f".{os.path.basename(src_abs)}.mp22_old_", dir=os.path.dirname(src_abs))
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
            "dst_dir": final_dir,
            "backup_dir": backup_abs,
            "net_stem": {"old": net_old_sh, "new": net_new_sh, "insert_idx": net_ins},
            "t2_inp": {"old": t2_old_sh, "new": t2_new_sh, "insert_idx": t2_ins},
            "opt_widened": [
                {"name": nm, "old": osh, "new": nsh, "insert_idx": ins, "turns_left_idx": tl_idx}
                for nm, osh, nsh, ins, tl_idx in opt_widened_info
            ],
            "opt_verify": opt_verify_msg,
            "removed_trt_caches": removed_caches,
            "sparse_planes": SL.SPARSE_PLANES,
            "n_scalars": SL.N_SCALARS,
            "bootstrap_match_equity": True,
            "verify": verify_report,
        }
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved_globals
        if stage_dir is not None and os.path.isdir(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="source 16-scalar checkpoint dir (never mutated unless --in-place)")
    ap.add_argument("--dst", default=None, help="destination 22-scalar checkpoint dir")
    ap.add_argument("--in-place", action="store_true", help="explicitly upgrade --src in place (requires --backup-dir)")
    ap.add_argument("--backup-dir", default=None, help="backup destination outside --src (required with --in-place)")
    ap.add_argument("--verify", action="store_true", default=True, help="run PyTorch + ONNX Runtime CPU parity check (default: enabled)")
    ap.add_argument("--no-verify", dest="verify", action="store_false", help="skip parity verification")
    ap.add_argument("--seed", type=int, default=12345, help="RNG seed for parity verification")
    ap.add_argument("--tol", type=float, default=1e-6, help="max allowed abs diff for PyTorch and ONNX parity (default: 1e-6)")
    args = ap.parse_args()

    if args.in_place:
        if not args.backup_dir:
            ap.error("--in-place requires --backup-dir")
    elif not args.dst:
        ap.error("--dst is required unless --in-place is explicitly passed")

    res = upgrade_checkpoint(
        args.src,
        dst_dir=args.dst,
        in_place=args.in_place,
        backup_dir=args.backup_dir,
        verify=args.verify,
        seed=args.seed,
        tol=args.tol,
    )

    print(f"=== add_mp_scalars.py ({res['mode']}) -> {res['dst_dir']} (sparse_planes={res['sparse_planes']}, n_scalars={res['n_scalars']})")
    if res["backup_dir"]:
        print(f"  backup:      {res['backup_dir']}")
    print(f"  net.pt stem: {res['net_stem']['old']} -> {res['net_stem']['new']} (6x 0.0 at dim-1 idx {res['net_stem']['insert_idx']})")
    print(f"  t2.pt inp:   {res['t2_inp']['old']} -> {res['t2_inp']['new']} (6x 0.0 at dim-1 idx {res['t2_inp']['insert_idx']})")
    if res["opt_widened"]:
        for w in res["opt_widened"]:
            print(
                f"  opt.pt:      {w['name']} {w['old']} -> {w['new']} "
                f"(exp_avg=0.0, exp_avg_sq=clone[turns_left idx {w['turns_left_idx']}] at dim-1 idx {w['insert_idx']})"
            )
        print(f"  opt verify:  {res['opt_verify']}")
    if res["removed_trt_caches"]:
        print(f"  removed TRT: {', '.join(res['removed_trt_caches'])}")
    vr = res["verify"]
    if vr is not None:
        print(
            f"  verify max_abs_diff: pytorch_fp64={vr['max_pytorch_fp64_diff']:.3e}, "
            f"pytorch_fp32_prob={vr['max_pytorch_fp32_prob_diff']:.3e}, "
            f"onnx_core={vr['max_onnx_diff']:.3e}"
        )
        for mode, mr in vr["modes"].items():
            print(f"    [{mode}] pt_fp64={mr['pytorch_fp64_max_diff']:.3e} {mr['pytorch_fp64_diffs']}")
            print(f"    [{mode}] pt_fp32={mr['pytorch_fp32_prob_max_diff']:.3e} (all={mr['pytorch_fp32_max_diff']:.3e}) {mr['pytorch_fp32_diffs']}")
            print(f"    [{mode}] onnx   ={mr['onnx_core_max_diff']:.3e} {mr['onnx_diffs']}")


if __name__ == "__main__":
    main()
