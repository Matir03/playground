#!/usr/bin/env python3
"""Zero-init weight surgery to upgrade a 46-slot lview checkpoint to 47-slot with LV_EXILE_SLOT=46.

Strictly CPU-only (forces CUDA_VISIBLE_DEVICES="" before importing torch/onnxruntime).

Usage:
  1. Out-of-place upgrade (default; NEVER mutates --src):
       python3 python/add_exile_slot.py \\
         --src data/models/minions/board10/nets/gen514 \\
         --dst /tmp/gen514_exile47 \\
         --verify

  2. In-place upgrade (explicit opt-in; requires --backup-dir):
       python3 python/add_exile_slot.py \\
         --src data/models/minions/board10/nets/gen514 \\
         --in-place \\
         --backup-dir data/models/minions/board10/backup_pre_exile47_g514

Exact surgery performed (Carbon #1048 CRITICAL-6 & CRITICAL-7):
  - Keeps `SPARSE_PLANES = 26` unchanged: `net.pt` and `tier1.onnx` require ZERO surgery
    and are copied byte-for-byte unchanged!
  - `t2.pt` (`kid.weight` `(92, C, 1, 1) -> (94, C, 1, 1)`, `kid.bias` `(92,) -> (94,)`):
      * Policy row at index `46` (`LV_EXILE_SLOT`): copied from stay-policy row `old[3]`
        (`LV_MOVE_OFF + 0 = 3`) with bias `old_bias[3] - 4.0` (paired with self-cell MoveGather
        `dp[:, :, 0]` in `T2Net.forward`, so `logit(exile) - logit(stay) == -4.0` everywhere,
        immune to cross-entropy logit drift; old value rows `46..92 -> 47..93` unchanged).
      * Value row at index `93`: copied from stay-value row `old[46 + 3]` (`old[49]`,
        i.e., `LV_MOVE_OFF + 0 = 3` in the value half) with bias `old_bias[46 + 3] - 1.5`
        (NEVER `0.0`, preventing sigmoid(0)=0.50 hallucinations in losing positions; paired with
        self-cell MoveGather `dv[:, :, 0]` so `vlog(exile) - vlog(stay) == -1.5` everywhere).
  - `opt.pt` (when present):
      * Splices `t2.kid.weight` and `t2.kid.bias`:
        - `exp_avg`: exact `0.0` at policy idx `46` and value idx `93`.
        - `exp_avg_sq` / `max_exp_avg_sq`: cloned from stay-policy row `3` at idx `46`
          and stay-value row `46 + 3 = 49` at idx `93`.
      * Updates `compat.group_shapes` while preserving `step` and `compat.bn_stats_crc`.
  - Writes `"lv_slots": 47` into `meta.json` and `lattice.json`, preserving `"n_scalars"`
    whether `16` or `22` (and preserving all other keys).
  - Re-exports `tier2.onnx` on CPU with 47-slot gather stride (`row * CELLS * 47 + cell * 47 + slot`).
  - Built-in `--verify`: verifies BOTH PyTorch (`T2Net`) and ONNX Runtime CPU (`tier2.onnx`)
    produce exact `max_abs_diff <= tol` (default `1e-6`) across ALL 46 existing slots (`0..45`),
    AND verifies slot `46` (`LV_EXILE_SLOT`) emits `logit - stay_logit == -4.0` and `value < stay_value`.
"""

import argparse
import copy
import filecmp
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

assert (
    SL.SPARSE_PLANES == 26
    and L.LV_SLOTS_V46 == 46
    and L.LV_EXILE_SLOT == 46
    and L.LV_SLOTS == 47
), (
    f"add_exile_slot.py requires SPARSE_PLANES=26, LV_SLOTS_V46=46, LV_EXILE_SLOT=46, LV_SLOTS=47; "
    f"got ({SL.SPARSE_PLANES}, {L.LV_SLOTS_V46}, {L.LV_EXILE_SLOT}, {L.LV_SLOTS})"
)

UNCHANGED_FILES = (
    "net.pt",
    "tier1.onnx",
    "value.onnx",
    "value_sparse.onnx",
    "cdf.pt",
    "cdf_sh4.pt",
    "rank.pt",
    "cdf.bin",
)
# Cdf2Head output shape depends on t2.slots (46 vs 47); omit stale 46-slot files so --cdf2 re-inits cleanly.
STALE_CDF2_FILES = frozenset({"cdf2.pt", "cdf2_sh4.pt", "cdf2_kth.pt"})
REGENERATED_FILES = frozenset({"t2.pt", "opt.pt", "tier2.onnx", "lattice.json", "meta.json"})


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

    L._SD_SHAPES_CACHE.pop(net_path, None)
    L._SD_SHAPES_CACHE.pop(t2_path, None)

    t1_arch = meta.get("t1_arch", "pos:128x10")
    t2_arch = meta.get("arch", "48x6")
    lview = bool(meta.get("lview", lattice_meta.get("lview", True)))
    if not lview:
        raise ValueError(f"Checkpoint {src_dir} is not an --lview model; exile slot surgery requires lview=True")
    lview_v2 = bool(meta.get("lview_v2", lattice_meta.get("lview_v2", False)))
    t1_from_t2 = bool(meta.get("t1_from_t2", False))
    t1_trunk = bool(meta.get("t1_trunk", False))
    t1_node = bool(
        meta.get("t1_node", False)
        or ("pos_value_bce_excess" in (meta.get("holdout") or {}))
        or ("pos_value_bce_excess" in (meta.get("holdout_before") or {}))
    )
    value_prior_tau = float(lattice_meta.get("value_prior_tau", meta.get("value_prior_tau", 0.0)))
    n_scalars = int(
        meta.get("n_scalars")
        or lattice_meta.get("n_scalars")
        or L.n_scalars_of(net_path, default=SL.N_SCALARS_S16)
    )
    if n_scalars not in SL.VALID_N_SCALARS:
        raise ValueError(f"Unexpected n_scalars={n_scalars} in {src_dir}; expected one of {SL.VALID_N_SCALARS}")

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
        "n_scalars": n_scalars,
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
    }


def _widen_t2_state_dict_exile(sd_t2):
    """Widen 46-slot (92-ch) t2.pt state_dict to 47-slot (94-ch). Refuses already-47-slot checkpoints."""
    w = sd_t2["kid.weight"]
    b = sd_t2["kid.bias"]
    exp_old = 2 * L.LV_SLOTS_V46  # 92
    exp_new = 2 * L.LV_SLOTS      # 94
    if w.shape[0] == exp_new:
        raise ValueError(f"t2.pt kid.weight already has 47-slot shape {tuple(w.shape)}; refusing to double-widen")
    if w.shape[0] != exp_old or b.shape[0] != exp_old:
        raise ValueError(
            f"Unexpected 46-slot T2Net kid shapes weight={tuple(w.shape)} bias={tuple(b.shape)}; "
            f"expected out_ch={exp_old}"
        )
    out, widened = L.widen_t2_kid_for_exile(sd_t2)
    assert widened
    return out, tuple(w.shape), tuple(out["kid.weight"].shape), tuple(b.shape), tuple(out["kid.bias"].shape)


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


def _build_t1_and_t2(cfg, sd_net, sd_t2, lv_slots):
    net1 = L.build_t1(
        cfg["t1_arch"],
        hex_planes=cfg["hex_planes"],
        rich_head=cfg["t1_rich_head"],
        pos_tf=cfg["pos_tf"],
        n_scalars=cfg["n_scalars"],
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
        n_scalars=cfg["n_scalars"],
        lv_slots=lv_slots,
    ).to("cpu")
    t2.load_state_dict(sd_t2)
    t2.eval()
    return net1, trunk, t2


@torch.no_grad()
def verify_parity(src_dir, dst_dir, seed=12345, tol=1e-6):
    """Verify `--src` (46-slot) vs `--dst` (47-slot) on PyTorch (`T2Net`) AND ONNX Runtime CPU (`tier2.onnx`):
      1. `net.pt` and `tier1.onnx` (when present) are byte-for-byte identical.
      2. Exact `max_abs_diff <= tol` across ALL 46 existing slots (`0..45`), `v2`, `extra`, `forward_root`, `forward_energy`.
      3. Slot `46` (`LV_EXILE_SLOT`) emits `logit == -4.0` (`max_abs_diff <= tol`) and `value < stay_value` everywhere.
    """
    src_abs = os.path.abspath(src_dir)
    dst_abs = os.path.abspath(dst_dir)
    cfg = _detect_checkpoint_config(src_abs)

    # 1. Confirm ZERO Tier-1 surgery: net.pt and tier1.onnx byte-for-byte unchanged
    if not filecmp.cmp(os.path.join(src_abs, "net.pt"), os.path.join(dst_abs, "net.pt"), shallow=False):
        raise RuntimeError("dst/net.pt differs from src/net.pt (expected byte-for-byte copy)")
    src_t1_onnx = os.path.join(src_abs, "tier1.onnx")
    dst_t1_onnx = os.path.join(dst_abs, "tier1.onnx")
    if os.path.exists(src_t1_onnx):
        if not os.path.exists(dst_t1_onnx) or not filecmp.cmp(src_t1_onnx, dst_t1_onnx, shallow=False):
            raise RuntimeError("dst/tier1.onnx differs from src/tier1.onnx (expected byte-for-byte copy)")

    saved_globals = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM = cfg["norm"]
        SL.GPOOL = cfg["gpool"]
        SL.GPOOL_SE = cfg["gpool_se"]

        sd_net = torch.load(os.path.join(src_abs, "net.pt"), map_location="cpu", weights_only=False)
        sd_t2_46 = torch.load(os.path.join(src_abs, "t2.pt"), map_location="cpu", weights_only=False)
        sd_t2_47 = torch.load(os.path.join(dst_abs, "t2.pt"), map_location="cpu", weights_only=False)

        # Verify exact spliced tensor entries in t2.pt (both policy & value relative to stay slot 3)
        stay_pol_old = L.LV_MOVE_OFF                 # 3
        stay_val_old = L.LV_SLOTS_V46 + L.LV_MOVE_OFF  # 49
        assert float((sd_t2_47["kid.weight"][L.LV_EXILE_SLOT] - sd_t2_46["kid.weight"][stay_pol_old]).abs().max().item()) == 0.0
        expected_exile_pb = float(sd_t2_46["kid.bias"][stay_pol_old].item()) + L.EXILE_POLICY_INIT_BIAS
        assert abs(float(sd_t2_47["kid.bias"][L.LV_EXILE_SLOT].item()) - expected_exile_pb) <= 1e-6
        assert float((sd_t2_47["kid.weight"][L.LV_SLOTS + L.LV_EXILE_SLOT] - sd_t2_46["kid.weight"][stay_val_old]).abs().max().item()) == 0.0
        expected_exile_vb = float(sd_t2_46["kid.bias"][stay_val_old].item()) + L.EXILE_VALUE_BIAS_MARGIN
        assert abs(float(sd_t2_47["kid.bias"][L.LV_SLOTS + L.LV_EXILE_SLOT].item()) - expected_exile_vb) <= 1e-6

        net1, trunk, t2_46 = _build_t1_and_t2(cfg, sd_net, sd_t2_46, L.LV_SLOTS_V46)
        _, _, t2_47 = _build_t1_and_t2(cfg, sd_net, sd_t2_47, L.LV_SLOTS)

        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        b = 6
        ns = cfg["n_scalars"]
        ridx = np.full((b, SL.MAX_ACTIVE), SL.SPARSE_DIM, dtype=np.int32)
        nidx = np.full((b, SL.MAX_ACTIVE), SL.SPARSE_DIM, dtype=np.int32)
        n_planes = torch.zeros((b, SL.SPARSE_PLANES, SL.N, SL.N), dtype=torch.float32)

        for i in range(b):
            r_feats = sorted(set(int(x) for x in rng.choice(13 * SL.CELLS, size=24, replace=False)))
            r_feats.append(L.LV_WATER * SL.CELLS + int(rng.integers(0, SL.CELLS)))
            r_feats = sorted(set(r_feats))
            ridx[i, : len(r_feats)] = r_feats

            n_feats = sorted(set(int(x) for x in rng.choice(SL.SPARSE_DIM, size=40, replace=False)))
            nidx[i, : len(n_feats)] = n_feats
            for f in n_feats:
                p, c = divmod(f, SL.CELLS)
                n_planes[i, p, c // SL.N, c % SL.N] = 1.0

        rscal_np = rng.uniform(-0.5, 1.0, size=(b, ns)).astype(np.float32)
        nscal_np = rng.uniform(-0.5, 1.0, size=(b, ns)).astype(np.float32)
        rscal_t = torch.from_numpy(rscal_np)
        nscal_t = torch.from_numpy(nscal_np)
        rx = L.dense_x(torch.from_numpy(ridx), rscal_t)
        nx = L.dense_x(torch.from_numpy(nidx), nscal_t)

        # 2. PyTorch exact parity across ALL 46 existing slots (both fp64 and fp32)
        h, _ = trunk(rx)
        logit46, vlog46, v2_46, extra46 = t2_46(h, nx)
        logit47, vlog47, v2_47, extra47 = t2_47(h, nx)

        logit46_3d = logit46.reshape(b, SL.CELLS, L.LV_SLOTS_V46)
        vlog46_3d = vlog46.reshape(b, SL.CELLS, L.LV_SLOTS_V46)
        logit47_3d = logit47.reshape(b, SL.CELLS, L.LV_SLOTS)
        vlog47_3d = vlog47.reshape(b, SL.CELLS, L.LV_SLOTS)

        v_rn46, v_rp46 = t2_46.forward_root(h, rx)
        v_rn47, v_rp47 = t2_47.forward_root(h, rx)
        grp = torch.arange(b, dtype=torch.long)
        e46 = t2_46.forward_energy(h, grp, n_planes, nscal_t)
        e47 = t2_47.forward_energy(h, grp, n_planes, nscal_t)

        pt_diffs = {
            "logit_46": float((logit46_3d - logit47_3d[:, :, : L.LV_SLOTS_V46]).abs().max().item()),
            "vlog_46": float((vlog46_3d - vlog47_3d[:, :, : L.LV_SLOTS_V46]).abs().max().item()),
            "value_46": float((torch.sigmoid(vlog46_3d) - torch.sigmoid(vlog47_3d[:, :, : L.LV_SLOTS_V46])).abs().max().item()),
            "v2": float((v2_46 - v2_47).abs().max().item()),
            "extra": float((extra46 - extra47).abs().max().item()),
            "v_root_node": float((v_rn46 - v_rn47).abs().max().item()),
            "v_root_pos": float((v_rp46 - v_rp47).abs().max().item()),
            "energy": float((e46 - e47).abs().max().item()),
        }
        pt_max = max(pt_diffs.values())
        if not np.isfinite(pt_max) or pt_max > tol:
            raise RuntimeError(f"PyTorch 46->47 parity check FAILED (tol={tol}): {pt_diffs}")

        # Verify fp64 exact mathematical parity too
        h_d, nx_d = h.double(), nx.double()
        t2_46_d = copy.deepcopy(t2_46).double()
        t2_47_d = copy.deepcopy(t2_47).double()
        l46_d, vl46_d, v2_46_d, ex46_d = t2_46_d(h_d, nx_d)
        l47_d, vl47_d, v2_47_d, ex47_d = t2_47_d(h_d, nx_d)
        l47_d_3d = l47_d.reshape(b, SL.CELLS, L.LV_SLOTS)
        vl47_d_3d = vl47_d.reshape(b, SL.CELLS, L.LV_SLOTS)
        # In fp64, compare against the exact fp32-stored bias difference so any residual tests
        # weight + MoveGather exact mathematical equality (<= 1e-12), while bias delta vs -4.0/-1.5
        # is asserted to <= 1e-6 above.
        pol_b_delta_d = t2_47_d.kid.bias[L.LV_EXILE_SLOT] - t2_47_d.kid.bias[L.LV_MOVE_OFF]
        val_b_delta_d = t2_47_d.kid.bias[L.LV_SLOTS + L.LV_EXILE_SLOT] - t2_47_d.kid.bias[L.LV_SLOTS + L.LV_MOVE_OFF]
        fp64_exile_logit_err = float(
            ((l47_d_3d[:, :, L.LV_EXILE_SLOT] - l47_d_3d[:, :, L.LV_MOVE_OFF]) - pol_b_delta_d)
            .abs()
            .max()
            .item()
        )
        fp64_exile_vlog_err = float(
            ((vl47_d_3d[:, :, L.LV_EXILE_SLOT] - vl47_d_3d[:, :, L.LV_MOVE_OFF]) - val_b_delta_d)
            .abs()
            .max()
            .item()
        )
        fp64_max = max(
            float((l46_d.reshape(b, SL.CELLS, L.LV_SLOTS_V46) - l47_d_3d[:, :, : L.LV_SLOTS_V46]).abs().max().item()),
            float((vl46_d.reshape(b, SL.CELLS, L.LV_SLOTS_V46) - vl47_d_3d[:, :, : L.LV_SLOTS_V46]).abs().max().item()),
            float((v2_46_d - v2_47_d).abs().max().item()),
            float((ex46_d - ex47_d).abs().max().item()),
            fp64_exile_logit_err,
            fp64_exile_vlog_err,
        )
        if not np.isfinite(fp64_max) or fp64_max > min(tol, 1e-12):
            raise RuntimeError(
                f"PyTorch fp64 46->47 parity/exile check FAILED: max={fp64_max} "
                f"(exile_logit_err={fp64_exile_logit_err}, exile_vlog_err={fp64_exile_vlog_err})"
            )

        # Verify slot 46 (LV_EXILE_SLOT) in PyTorch fp32 (strictly relative to stay slot 3 everywhere;
        # allow 10x tol / 1e-5 for fp32 oneDNN channel-blocked Conv2d rounding on magnitude ~10 logits;
        # exact mathematical identity is already asserted above in fp64 <= 1e-12):
        logit_tol = max(10.0 * tol, 1e-5)
        # 1) Policy logit(exile) - logit(stay) == -4.0 everywhere (including with MoveGather!)
        pt_exile_logit = logit47_3d[:, :, L.LV_EXILE_SLOT]
        pt_stay_logit = logit47_3d[:, :, L.LV_MOVE_OFF]
        pt_exile_logit_err = float(((pt_exile_logit - pt_stay_logit) - L.EXILE_POLICY_INIT_BIAS).abs().max().item())
        if not np.isfinite(pt_exile_logit_err) or pt_exile_logit_err > logit_tol:
            raise RuntimeError(
                f"PyTorch (exile_logit - stay_logit) != {L.EXILE_POLICY_INIT_BIAS}: max_err={pt_exile_logit_err} (tol={logit_tol})"
            )

        # 2) Full vlog(exile) - vlog(stay) == -1.5 everywhere (including with MoveGather!)
        pt_kid_val_delta = vlog47_3d[:, :, L.LV_EXILE_SLOT] - vlog47_3d[:, :, L.LV_MOVE_OFF]
        pt_kid_val_delta_err = float((pt_kid_val_delta - L.EXILE_VALUE_BIAS_MARGIN).abs().max().item())
        if not np.isfinite(pt_kid_val_delta_err) or pt_kid_val_delta_err > logit_tol:
            raise RuntimeError(
                f"PyTorch (exile_vlog - stay_vlog) != {L.EXILE_VALUE_BIAS_MARGIN}: max_err={pt_kid_val_delta_err} (tol={logit_tol})"
            )

        # 3) Full T2Net value < stay_value strictly 100% everywhere (with and without move_gather)
        pt_exile_val = torch.sigmoid(vlog47_3d[:, :, L.LV_EXILE_SLOT])
        pt_stay_val = torch.sigmoid(vlog47_3d[:, :, L.LV_MOVE_OFF])
        pt_val_gap = pt_stay_val - pt_exile_val
        pt_val_gap_min = float(pt_val_gap.min().item())
        pt_val_gap_mean = float(pt_val_gap.mean().item())
        pt_frac_below = float((pt_exile_val < pt_stay_val).float().mean().item())
        if not bool((pt_exile_val < pt_stay_val).all()):
            raise RuntimeError(
                f"PyTorch exile value is NOT strictly < stay value everywhere: min(stay - exile)={pt_val_gap_min:.6f}, "
                f"frac={pt_frac_below:.4f}"
            )

        # 3. ONNX Runtime CPU verification across ALL 46 existing slots + slot 46
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1

        t2_new_sess = ort.InferenceSession(os.path.join(dst_abs, "tier2.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

        src_t2_onnx = os.path.join(src_abs, "tier2.onnx")
        ref_onnx_tmp = None
        try:
            if not os.path.exists(src_t2_onnx):
                ref_onnx_tmp = tempfile.mkdtemp(prefix="exile_ref46_onnx_")
                src_t2_onnx = os.path.join(ref_onnx_tmp, "tier2.onnx")
                L.export_tier2_onnx(t2_46, net1.stem[0].out_channels, src_t2_onnx, torch.device("cpu"), n_scalars=ns)

            t2_old_sess = ort.InferenceSession(src_t2_onnx, sess_options=so, providers=["CPUExecutionProvider"])

            if os.path.exists(dst_t1_onnx):
                t1_sess = ort.InferenceSession(dst_t1_onnx, sess_options=so, providers=["CPUExecutionProvider"])
                _, hs_np = t1_sess.run(None, {"ridx": ridx, "rscal": rscal_np})
            else:
                hs_np = h.half().numpy()

            hidx_np = np.arange(b, dtype=np.int32)

            # Build flat kid indices covering EVERY (row, cell, slot) for all 46 existing slots!
            rows = np.repeat(np.arange(b, dtype=np.int32), SL.CELLS * L.LV_SLOTS_V46)
            cells = np.tile(np.repeat(np.arange(SL.CELLS, dtype=np.int32), L.LV_SLOTS_V46), b)
            slots = np.tile(np.arange(L.LV_SLOTS_V46, dtype=np.int32), b * SL.CELLS)
            kid46_all = (rows * (SL.CELLS * L.LV_SLOTS_V46) + cells * L.LV_SLOTS_V46 + slots).astype(np.int32)
            kid47_all = (rows * (SL.CELLS * L.LV_SLOTS) + cells * L.LV_SLOTS + slots).astype(np.int32)

            old_out = t2_old_sess.run(None, {"hs": hs_np, "hidx": hidx_np, "nidx": nidx, "nscal": nscal_np, "kid": kid46_all})
            new_out = t2_new_sess.run(None, {"hs": hs_np, "hidx": hidx_np, "nidx": nidx, "nscal": nscal_np, "kid": kid47_all})
            for arr in new_out:
                if not np.isfinite(arr).all():
                    raise RuntimeError("Non-finite output from dst tier2.onnx")

            onnx_diffs = {
                "logit_46": float(np.max(np.abs(old_out[0] - new_out[0]))),
                "value_46": float(np.max(np.abs(old_out[1] - new_out[1]))),
                "v2": float(np.max(np.abs(old_out[2] - new_out[2]))),
                "energy": float(np.max(np.abs(old_out[3] - new_out[3]))),
            }
            onnx_max = max(onnx_diffs.values())
            if not np.isfinite(onnx_max) or onnx_max > tol:
                raise RuntimeError(f"ONNX 46->47 parity check FAILED (tol={tol}): {onnx_diffs}")

            # Verify slot 46 (LV_EXILE_SLOT) vs stay (slot 3) on ONNX Runtime CPU across every (row, cell)
            rc_rows = np.repeat(np.arange(b, dtype=np.int32), SL.CELLS)
            rc_cells = np.tile(np.arange(SL.CELLS, dtype=np.int32), b)
            kid47_exile = (rc_rows * (SL.CELLS * L.LV_SLOTS) + rc_cells * L.LV_SLOTS + L.LV_EXILE_SLOT).astype(np.int32)
            kid47_stay = (rc_rows * (SL.CELLS * L.LV_SLOTS) + rc_cells * L.LV_SLOTS + L.LV_MOVE_OFF).astype(np.int32)

            exile_out = t2_new_sess.run(None, {"hs": hs_np, "hidx": hidx_np, "nidx": nidx, "nscal": nscal_np, "kid": kid47_exile})
            stay_out = t2_new_sess.run(None, {"hs": hs_np, "hidx": hidx_np, "nidx": nidx, "nscal": nscal_np, "kid": kid47_stay})

            onnx_exile_logit_err = float(np.max(np.abs((exile_out[0] - stay_out[0]) - L.EXILE_POLICY_INIT_BIAS)))
            if not np.isfinite(onnx_exile_logit_err) or onnx_exile_logit_err > logit_tol:
                raise RuntimeError(
                    f"ONNX (exile_logit - stay_logit) != {L.EXILE_POLICY_INIT_BIAS}: max_err={onnx_exile_logit_err} (tol={logit_tol})"
                )

            onnx_val_gap = stay_out[1] - exile_out[1]
            onnx_val_gap_min = float(np.min(onnx_val_gap))
            onnx_val_gap_mean = float(np.mean(onnx_val_gap))
            onnx_frac_below = float(np.mean(exile_out[1] < stay_out[1]))
            if not bool(np.all(exile_out[1] < stay_out[1])):
                raise RuntimeError(
                    f"ONNX exile value is NOT strictly < stay value everywhere: min(stay - exile)={onnx_val_gap_min:.6f}, "
                    f"frac={onnx_frac_below:.4f}"
                )

            return {
                "n_scalars": ns,
                "n_checked_46_entries": int(len(kid46_all)),
                "n_checked_exile_entries": int(len(kid47_exile)),
                "pytorch_fp64_max_diff": fp64_max,
                "pytorch_fp32_diffs": pt_diffs,
                "pytorch_fp32_max_diff": pt_max,
                "pytorch_exile_logit_err": pt_exile_logit_err,
                "pytorch_kid_val_delta_err": pt_kid_val_delta_err,
                "pytorch_stay_minus_exile_min": pt_val_gap_min,
                "pytorch_stay_minus_exile_mean": pt_val_gap_mean,
                "pytorch_exile_lt_stay_frac": pt_frac_below,
                "onnx_diffs": onnx_diffs,
                "onnx_max_diff": onnx_max,
                "onnx_exile_logit_err": onnx_exile_logit_err,
                "onnx_stay_minus_exile_min": onnx_val_gap_min,
                "onnx_stay_minus_exile_mean": onnx_val_gap_mean,
                "onnx_exile_lt_stay_frac": onnx_frac_below,
            }
        finally:
            if ref_onnx_tmp is not None and os.path.isdir(ref_onnx_tmp):
                shutil.rmtree(ref_onnx_tmp, ignore_errors=True)
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved_globals


def _copy_extra_non_cache_files(src_dir, dst_dir):
    """Preserve all non-regenerated, non-stale-cdf2, non-*.trt_cache files/symlinks from `src_dir` into `dst_dir`."""
    for fn in sorted(os.listdir(src_dir)):
        if fn in REGENERATED_FILES or fn in STALE_CDF2_FILES or fn.endswith(".trt_cache"):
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
    """Upgrade a 46-slot checkpoint to 47-slot (`LV_EXILE_SLOT=46`) via zero-init `t2.pt` surgery.

    NEVER mutates `src_dir` unless `in_place=True` is explicitly passed (and `backup_dir` is provided).
    Copies `net.pt` and `tier1.onnx` unchanged (ZERO PosNet/Tier1 surgery), widens `t2.pt` and `opt.pt`,
    re-exports `tier2.onnx` on CPU, and runs `--verify` BEFORE committing the directory rename/swap.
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

        sd_net_raw = torch.load(os.path.join(src_abs, "net.pt"), map_location="cpu", weights_only=False)
        sd_t2_raw = torch.load(os.path.join(src_abs, "t2.pt"), map_location="cpu", weights_only=False)
        sd_t2_new, kw_old_sh, kw_new_sh, kb_old_sh, kb_new_sh = _widen_t2_state_dict_exile(sd_t2_raw)

        net1, _, t2 = _build_t1_and_t2(cfg, sd_net_raw, sd_t2_new, L.LV_SLOTS)
        c_trunk = net1.stem[0].out_channels

        if in_place:
            stage_parent = os.path.dirname(src_abs)
            stage_prefix = f".{os.path.basename(src_abs)}.exile47_stage_"
        else:
            stage_parent = os.path.dirname(dst_abs)
            os.makedirs(stage_parent, exist_ok=True)
            stage_prefix = f".{os.path.basename(dst_abs)}.exile47_stage_"
        stage_dir = tempfile.mkdtemp(prefix=stage_prefix, dir=stage_parent)
        shutil.copymode(src_abs, stage_dir)
        work_out = stage_dir

        # Copy net.pt, tier1.onnx, and other untouched files byte-for-byte unchanged!
        omitted_cdf2_files = [fn for fn in sorted(STALE_CDF2_FILES) if os.path.exists(os.path.join(src_abs, fn))]
        if in_place:
            _copy_extra_non_cache_files(src_abs, work_out)
        else:
            for fn in UNCHANGED_FILES:
                sp = os.path.join(src_abs, fn)
                dp = os.path.join(work_out, fn)
                if os.path.exists(sp):
                    shutil.copy2(sp, dp)

        # Save widened t2.pt
        torch.save(t2.state_dict(), os.path.join(work_out, "t2.pt"))

        # Widen opt.pt if present
        opt_widened_info = []
        opt_verify_msg = None
        src_opt = os.path.join(src_abs, "opt.pt")
        if os.path.exists(src_opt):
            opt_payload = torch.load(src_opt, map_location="cpu", weights_only=False)
            energy_only = bool((opt_payload.get("compat") or {}).get("energy_only", False))
            dst_opt = os.path.join(work_out, "opt.pt")
            if energy_only:
                shutil.copy2(src_opt, dst_opt)
            else:
                new_opt_payload, opt_widened_info = L.widen_opt_payload_for_exile(opt_payload)
                if not opt_widened_info:
                    raise RuntimeError(
                        f"opt.pt present at {src_opt}, but no 46-slot t2.kid.* tensors were widened "
                        f"(already 47-slot or unexpected compat layout)"
                    )
                torch.save(new_opt_payload, dst_opt)
            opt_verify_msg = _verify_opt_warm_load(dst_opt, net1, t2)

        # Re-export ONLY tier2.onnx on CPU with 47-slot gather stride
        L.export_tier2_onnx(t2, c_trunk, os.path.join(work_out, "tier2.onnx"), torch.device("cpu"), n_scalars=cfg["n_scalars"])

        # Update lattice.json ("lv_slots": 47), preserving n_scalars (16 or 22),
        # bootstrap_match_equity (if set), and all other keys
        bootstrap_me = bool(
            cfg["lattice_meta"].get(
                "bootstrap_match_equity",
                cfg["meta"].get("bootstrap_match_equity", False),
            )
        )
        lat_out = dict(cfg["lattice_meta"])
        lat_out.setdefault("c_trunk", c_trunk)
        lat_out.setdefault("trunk_gather", True)
        lat_out["sparse_planes"] = SL.SPARSE_PLANES
        lat_out["lview"] = True
        if cfg["lview_v2"]:
            lat_out["lview_v2"] = True
        if cfg["value_prior_tau"] > 0:
            lat_out["value_prior_tau"] = cfg["value_prior_tau"]
        lat_out["n_scalars"] = cfg["n_scalars"]
        lat_out["lv_slots"] = L.LV_SLOTS
        if bootstrap_me:
            lat_out["bootstrap_match_equity"] = True
        with open(os.path.join(work_out, "lattice.json"), "w") as f:
            json.dump(lat_out, f)

        # Update meta.json ("lv_slots": 47), preserving n_scalars (16 or 22),
        # bootstrap_match_equity (if set), and all other keys
        meta_out = dict(cfg["meta"])
        meta_out["sparse_planes"] = SL.SPARSE_PLANES
        meta_out["n_scalars"] = cfg["n_scalars"]
        meta_out["lv_slots"] = L.LV_SLOTS
        if bootstrap_me:
            meta_out["bootstrap_match_equity"] = True
        meta_out.setdefault("t1_arch", cfg["t1_arch"])
        meta_out.setdefault("arch", cfg["t2_arch"])
        meta_out.setdefault("lview", cfg["lview"])
        meta_out.setdefault("norm", cfg["norm"])
        with open(os.path.join(work_out, "meta.json"), "w") as f:
            json.dump(meta_out, f, indent=1)

        # Run full CPU parity + slot-46 verification BEFORE committing directory rename/swap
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
                old_dir = tempfile.mkdtemp(prefix=f".{os.path.basename(src_abs)}.exile47_old_", dir=os.path.dirname(src_abs))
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
            "t2_kid_weight": {"old": kw_old_sh, "new": kw_new_sh},
            "t2_kid_bias": {"old": kb_old_sh, "new": kb_new_sh},
            "opt_widened": [
                {"name": nm, "old": osh, "new": nsh, "stay_pol_idx": sp, "stay_val_idx": sv}
                for nm, osh, nsh, sp, sv in opt_widened_info
            ],
            "opt_verify": opt_verify_msg,
            "omitted_cdf2_files": omitted_cdf2_files,
            "removed_trt_caches": removed_caches,
            "sparse_planes": SL.SPARSE_PLANES,
            "n_scalars": cfg["n_scalars"],
            "lv_slots": L.LV_SLOTS,
            "verify": verify_report,
        }
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved_globals
        if stage_dir is not None and os.path.isdir(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="source 46-slot checkpoint dir (never mutated unless --in-place)")
    ap.add_argument("--dst", default=None, help="destination 47-slot checkpoint dir")
    ap.add_argument("--in-place", action="store_true", help="explicitly upgrade --src in place (requires --backup-dir)")
    ap.add_argument("--backup-dir", default=None, help="backup destination outside --src (required with --in-place)")
    ap.add_argument("--verify", action="store_true", default=True, help="run PyTorch + ONNX Runtime CPU parity & exile-slot check (default: enabled)")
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

    print(
        f"=== add_exile_slot.py ({res['mode']}) -> {res['dst_dir']} "
        f"(sparse_planes={res['sparse_planes']}, n_scalars={res['n_scalars']}, lv_slots={res['lv_slots']})"
    )
    if res["backup_dir"]:
        print(f"  backup:        {res['backup_dir']}")
    print("  net.pt/t1.onnx: copied unchanged (0 PosNet/Tier1 surgery)")
    print(f"  t2.kid.weight: {res['t2_kid_weight']['old']} -> {res['t2_kid_weight']['new']} (row 46 = old[3], row 93 = old[49])")
    print(f"  t2.kid.bias:   {res['t2_kid_bias']['old']} -> {res['t2_kid_bias']['new']} (row 46 = old[3] - 4.0, row 93 = old[49] - 1.5)")
    if res["opt_widened"]:
        for w in res["opt_widened"]:
            print(
                f"  opt.pt:        {w['name']} {w['old']} -> {w['new']} "
                f"(exp_avg=0.0, exp_avg_sq=clone[stay_pol={w['stay_pol_idx']}, stay_val={w['stay_val_idx']}])"
            )
        print(f"  opt verify:    {res['opt_verify']}")
    if res["omitted_cdf2_files"]:
        print(f"  omitted cdf2:  {', '.join(res['omitted_cdf2_files'])} (stale 46-slot Cdf2Head omitted; --cdf2 will re-init for 47 slots)")
    if res["removed_trt_caches"]:
        print(f"  removed TRT:   {', '.join(res['removed_trt_caches'])}")
    vr = res["verify"]
    if vr is not None:
        print(
            f"  verify 46-slot max_abs_diff ({vr['n_checked_46_entries']} ONNX entries): "
            f"pt_fp64={vr['pytorch_fp64_max_diff']:.3e}, pt_fp32={vr['pytorch_fp32_max_diff']:.3e}, "
            f"onnx={vr['onnx_max_diff']:.3e}"
        )
        print(f"    pt_fp32: {vr['pytorch_fp32_diffs']}")
        print(f"    onnx:    {vr['onnx_diffs']}")
        print(
            f"  verify slot 46 ({vr['n_checked_exile_entries']} cells): "
            f"pt_logit_err={vr['pytorch_exile_logit_err']:.3e}, onnx_logit_err={vr['onnx_exile_logit_err']:.3e}, "
            f"kid_val_delta_err={vr['pytorch_kid_val_delta_err']:.3e}, "
            f"pt(stay-exile) mean={vr['pytorch_stay_minus_exile_mean']:.4f} frac<stay={vr['pytorch_exile_lt_stay_frac']:.4f}, "
            f"onnx(stay-exile) mean={vr['onnx_stay_minus_exile_mean']:.4f} frac<stay={vr['onnx_exile_lt_stay_frac']:.4f}"
        )


if __name__ == "__main__":
    main()
