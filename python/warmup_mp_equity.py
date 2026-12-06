#!/usr/bin/env python3
"""Lossless multi-point equity distillation / warm-up for 22-scalar Minions checkpoints.

Teaches a 22-scalar checkpoint (e.g. from `python/add_mp_scalars.py` or a trained 22-scalar gen)
the exact analytical `match_equity(x, y, p_board)` across all `(pts_left_me, pts_left_opp) in {1, 2, 3}^2`
while anchoring 1-point `(1, 1)` values, T2 policy (per-cell KL), and T2 energy (MSE) to the
frozen 1-point teacher, with all BatchNorm layers frozen in eval mode so running stats never drift.

Exports an out-of-place checkpoint to `--dst` (NEVER mutates `--src`) with
`bootstrap_match_equity` omitted/false so native 22-scalar match equity can be enabled permanently.

Usage:
  python3 python/warmup_mp_equity.py \\
    --src data/models/minions/board10/nets/gen514 \\
    --dst data/models/minions/board10/nets/gen514_mpwarm \\
    --data data/models/minions/board10/data/gen512 data/models/minions/board10/data/gen513 data/models/minions/board10/data/gen514 \\
    --verify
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
import time
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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
    f"warmup_mp_equity.py requires SPARSE_PLANES=26, N_SCALARS_S16=16, N_SCALARS=22; "
    f"got ({SL.SPARSE_PLANES}, {SL.N_SCALARS_S16}, {SL.N_SCALARS})"
)

AUX_FILES = ("cdf.pt", "cdf_sh4.pt", "cdf2.pt", "cdf2_sh4.pt", "cdf2_kth.pt", "rank.pt", "cdf.bin")

# ---------------------------------------------------------------------------
# Exact analytical match_equity DP table (crates/games/minions/src/game.rs:219-269)
# ---------------------------------------------------------------------------
MATCH_EQUITY_OPENER_F = 0.5
MATCH_EQUITY_MAX_PTW = 16


def _build_fresh_match_table(max_ptw=MATCH_EQUITY_MAX_PTW, opener_f=MATCH_EQUITY_OPENER_F):
    """Exact reproduction of `crates/games/minions/src/game.rs::fresh_match_table`."""
    t = [[0.0] * (max_ptw + 1) for _ in range(max_ptw + 1)]
    for y in range(1, max_ptw + 1):
        t[0][y] = 1.0
    for s in range(2, 2 * max_ptw + 1):
        x_lo = max(1, s - max_ptw)
        x_hi = min(s - 1, max_ptw)
        for x in range(x_lo, x_hi + 1):
            y = s - x
            a = t[x - 1][y]
            b = 1.0 - t[y - 1][x]
            t[x][y] = opener_f * a + (1.0 - opener_f) * b
    return t


FRESH_MATCH_TABLE = _build_fresh_match_table()


def match_equity_ab(x, y):
    """Return affine `(a, b)` such that `match_equity_xy(x, y, p) = b + (a - b) * p`.

    Matches `crates/games/minions/src/game.rs::match_equity` for
    `x = pts_left_me`, `y = pts_left_opp` (`f = 0.5`).
    """
    xi = int(x)
    yi = int(y)
    if xi <= 0:
        return 1.0, 1.0
    if yi <= 0:
        return 0.0, 0.0
    xc = min(xi, MATCH_EQUITY_MAX_PTW)
    yc = min(yi, MATCH_EQUITY_MAX_PTW)
    a = 1.0 if xc == 1 else FRESH_MATCH_TABLE[xc - 1][yc]
    b = 0.0 if yc == 1 else 1.0 - FRESH_MATCH_TABLE[yc - 1][xc]
    return a, b


def _build_ab_tables_np():
    n = MATCH_EQUITY_MAX_PTW + 1
    a_tbl = np.zeros((n, n), dtype=np.float64)
    b_tbl = np.zeros((n, n), dtype=np.float64)
    for x in range(n):
        for y in range(n):
            a_tbl[x, y], b_tbl[x, y] = match_equity_ab(x, y)
    return a_tbl, b_tbl


_A_TABLE_NP, _B_TABLE_NP = _build_ab_tables_np()
_AB_TORCH_CACHE = {}


def _get_ab_tables_torch(device, dtype):
    key = (str(device), dtype)
    cached = _AB_TORCH_CACHE.get(key)
    if cached is None:
        a_t = torch.tensor(_A_TABLE_NP, device=device, dtype=dtype)
        b_t = torch.tensor(_B_TABLE_NP, device=device, dtype=dtype)
        cached = (a_t, b_t)
        _AB_TORCH_CACHE[key] = cached
    return cached


def match_equity_xy(x, y, board_p):
    """Exact analytical `match_equity(x, y, board_p)` matching `game.rs::match_equity`.

    `x = pts_left_me`, `y = pts_left_opp`, `board_p` is mover-POV single-board win probability.
    Supports Python floats, NumPy arrays, and PyTorch tensors.
    """
    if isinstance(board_p, torch.Tensor):
        if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
            xt = torch.as_tensor(x, dtype=torch.long, device=board_p.device).clamp(0, MATCH_EQUITY_MAX_PTW)
            yt = torch.as_tensor(y, dtype=torch.long, device=board_p.device).clamp(0, MATCH_EQUITY_MAX_PTW)
            a_tbl, b_tbl = _get_ab_tables_torch(board_p.device, board_p.dtype)
            a = a_tbl[xt, yt]
            b = b_tbl[xt, yt]
            return b + (a - b) * board_p
        if int(x) == 1 and int(y) == 1:
            return board_p
        a, b = match_equity_ab(x, y)
        return b + (a - b) * board_p
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        xa = np.clip(np.asarray(x, dtype=np.int64), 0, MATCH_EQUITY_MAX_PTW)
        ya = np.clip(np.asarray(y, dtype=np.int64), 0, MATCH_EQUITY_MAX_PTW)
        a = _A_TABLE_NP[xa, ya]
        b = _B_TABLE_NP[xa, ya]
        return b + (a - b) * np.asarray(board_p, dtype=np.float64)
    if int(x) == 1 and int(y) == 1:
        return float(board_p) if not isinstance(board_p, np.ndarray) else board_p
    a, b = match_equity_ab(x, y)
    return b + (a - b) * board_p


# ---------------------------------------------------------------------------
# Exact 22-scalar MP encoding (crates/games/minions/src/steps.rs::write_mp_scalars)
#   sc[16] = u8::from(base.spawn_locked) as f32
#   sc[17] = f32::from(pts_left_me) / 3.0
#   sc[18] = f32::from(pts_left_opp) / 3.0
#   sc[19] = (f32::from(pts_left_opp) - f32::from(pts_left_me)) / 3.0
#   sc[20] = u8::from(pts_left_me > 1) as f32
#   sc[21] = u8::from(pts_left_opp > 1) as f32
# ---------------------------------------------------------------------------
MP_PAIRS_ALL = [(x, y) for x in (1, 2, 3) for y in (1, 2, 3)]
MP_PAIRS_NON_1PT = [(x, y) for x in (1, 2, 3) for y in (1, 2, 3) if not (x == 1 and y == 1)]


def encode_mp_scalars_np(x, y, spawn_locked=0):
    """Exact Rust `steps.rs::write_mp_scalars` encoding of `sc[..., 16:22]` as float32."""
    xf = np.asarray(x, dtype=np.float32)
    yf = np.asarray(y, dtype=np.float32)
    slf = np.asarray(spawn_locked, dtype=np.float32)
    xf, yf, slf = np.broadcast_arrays(xf, yf, slf)
    three = np.float32(3.0)
    return np.stack(
        [
            slf.astype(np.float32, copy=False),
            xf / three,
            yf / three,
            (yf - xf) / three,
            (xf > np.float32(1.0)).astype(np.float32),
            (yf > np.float32(1.0)).astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32, copy=False)


def encode_mp_scalars_torch(x, y, spawn_locked=None, device=None):
    """Exact Rust `steps.rs::write_mp_scalars` encoding of `sc[..., 16:22]` as float32 Tensor."""
    xf = torch.as_tensor(x, dtype=torch.float32, device=device)
    yf = torch.as_tensor(y, dtype=torch.float32, device=xf.device)
    if spawn_locked is None:
        slf = torch.zeros_like(xf)
    else:
        slf = torch.as_tensor(spawn_locked, dtype=torch.float32, device=xf.device)
    xf, yf, slf = torch.broadcast_tensors(xf, yf, slf)
    three = torch.tensor(3.0, dtype=torch.float32, device=xf.device)
    return torch.stack(
        [
            slf,
            xf / three,
            yf / three,
            (yf - xf) / three,
            (xf > 1.0).to(torch.float32),
            (yf > 1.0).to(torch.float32),
        ],
        dim=-1,
    )


def overwrite_mp_scalars_dense(x_dense, pts_me, pts_opp, spawn_locked=None):
    """Return a copy of dense feature tensor `[B, SPARSE_DIM + 22]` with match-score scalars overwritten.

    When `spawn_locked is None` (default), preserves existing `sc[:, 16]` (`spawn_locked`) and only
    updates `sc[:, 17:22]` (`pts_left_me/3`, `pts_left_opp/3`, `(opp-me)/3`, `me>1`, `opp>1`).
    When `spawn_locked` is explicitly provided, writes all 6 columns `sc[:, 16:22]`.
    """
    out = x_dense.clone()
    mp6 = encode_mp_scalars_torch(pts_me, pts_opp, spawn_locked=spawn_locked, device=x_dense.device)
    if spawn_locked is None:
        out[:, SL.SPARSE_DIM + SL.N_SCALARS_S16 + 1 : SL.SPARSE_DIM + SL.N_SCALARS] = mp6[..., 1:].to(dtype=out.dtype)
    else:
        out[:, SL.SPARSE_DIM + SL.N_SCALARS_S16 : SL.SPARSE_DIM + SL.N_SCALARS] = mp6.to(dtype=out.dtype)
    return out


# ---------------------------------------------------------------------------
# Checkpoint config & model helpers
# ---------------------------------------------------------------------------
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

    net_ns = L.n_scalars_of(net_path)
    t2_ns = L.n_scalars_of(t2_path)
    if net_ns != SL.N_SCALARS or t2_ns != SL.N_SCALARS:
        raise ValueError(
            f"warmup_mp_equity.py requires a 22-scalar checkpoint; got net.pt={net_ns}, t2.pt={t2_ns}. "
            f"Run python/add_mp_scalars.py first."
        )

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


def _build_models_22(cfg, sd_net, sd_t2, dev):
    net1 = L.build_t1(
        cfg["t1_arch"],
        hex_planes=cfg["hex_planes"],
        rich_head=cfg["t1_rich_head"],
        pos_tf=cfg["pos_tf"],
        n_scalars=SL.N_SCALARS,
    ).to(dev)
    net1.load_state_dict(sd_net)
    trunk = L.Trunk(net1, update_unused_head_bn=False).to(dev)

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
    ).to(dev)
    t2.load_state_dict(sd_t2)
    return net1, trunk, t2


def _freeze_all_bn(module):
    """Put all BatchNorm layers in eval() mode so running_mean/running_var never drift."""
    count = 0
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            m.eval()
            count += 1
    return count


def _mp_slice_bounds(net1, t2):
    """Exact dim-1 index slices for the 6 MP scalars in `net1.stem[0].weight` and `t2.inp[0].weight`."""
    if isinstance(net1, L.PosNet):
        stem_lo = L.POS_PLANES + L.POS_SCALARS_S16  # 14 + 13 = 27
    else:
        stem_lo = SL.SPARSE_PLANES + SL.N_SCALARS_S16  # 26 + 16 = 42
    stem_hi = stem_lo + SL.N_MP_SCALARS

    c_trunk = net1.stem[0].out_channels
    t2_lo = c_trunk + SL.SPARSE_PLANES + SL.N_SCALARS_S16
    t2_hi = t2_lo + SL.N_MP_SCALARS
    assert t2_hi == t2.inp[0].weight.shape[1], (t2_hi, t2.inp[0].weight.shape)
    return (stem_lo, stem_hi), (t2_lo, t2_hi)


# ---------------------------------------------------------------------------
# Data loading & disjoint train/holdout split
# ---------------------------------------------------------------------------
def _is_1pt_scalars(sc):
    """True for rows whose MP scalars correspond to 1-point play (`pts_me=1, pts_opp=1`)."""
    one_third = np.float32(1.0 / 3.0)
    return (np.abs(sc[:, 17] - one_third) < 1e-4) & (np.abs(sc[:, 18] - one_third) < 1e-4)


def _slice_t2(recs, kids, keep_idx):
    keep_idx = np.asarray(keep_idx, dtype=np.int64)
    if len(keep_idx) == 0:
        return np.zeros(0, dtype=recs.dtype), np.zeros(0, dtype=kids.dtype)
    nk = recs["kids"].astype(np.int64)
    off = np.cumsum(nk) - nk
    sub_recs = np.ascontiguousarray(recs[keep_idx])
    sub_nk = sub_recs["kids"].astype(np.int64)
    tot_k = int(sub_nk.sum())
    if tot_k == 0:
        return sub_recs, np.zeros(0, dtype=kids.dtype)
    sub_kids = np.empty(tot_k, dtype=kids.dtype)
    pos = 0
    for r_idx, k_cnt in zip(keep_idx, sub_nk):
        if k_cnt > 0:
            s = int(off[r_idx])
            sub_kids[pos : pos + int(k_cnt)] = kids[s : s + int(k_cnt)]
            pos += int(k_cnt)
    assert pos == tot_k
    return sub_recs, sub_kids


def _t1_from_t2_roots(recs):
    """Fallback: construct synthetic MSTP-format turn-start records from T2 roots."""
    out = np.zeros(len(recs), dtype=SL.REC_DTYPE)
    out["n_active"] = recs["rn"]
    out["active"] = recs["ract"]
    out["scalars"] = recs["rscal"]
    out["stage"] = 0
    out["turn"] = recs["turn"]
    return out


def _root_board_keys(active, n_active, scalars):
    """Canonical 64-bit root-board key per row from board planes (`0..13` + `LV_WATER=25`)
    and turn-start position scalars `sc[:, :13]`. Identical turn-start positions produce
    identical keys across BOTH T1 (`MSTP`) and T2 (`MLT2` root) records."""
    n = len(n_active)
    keys = np.empty(n, dtype=np.uint64)
    if n == 0:
        return keys
    n_max = active.shape[1]
    slots = np.arange(n_max, dtype=np.uint16)[None, :]
    cells = SL.CELLS
    water_lo = L.LV_WATER * cells
    water_hi = (L.LV_WATER + 1) * cells
    board_hi = L.POS_BOARD_PLANES * cells

    chunk = 65536
    sb = L.POS_SCALARS_S16 * 4
    ab = n_max * 2
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        m = hi - lo
        na = np.asarray(n_active[lo:hi], dtype=np.uint16)
        act_sub = np.asarray(active[lo:hi], dtype=np.uint16)
        live = slots < na[:, None]
        is_board = (act_sub < board_hi) | ((act_sub >= water_lo) & (act_sub < water_hi))
        a_canon = np.where(live & is_board, act_sub, np.uint16(0xFFFF))
        a_canon.sort(axis=1)
        s_sub = np.asarray(scalars[lo:hi, : L.POS_SCALARS_S16], dtype=np.float32)
        s_canon = np.where(s_sub == 0.0, np.float32(0.0), s_sub)
        a_bytes = np.ascontiguousarray(a_canon, dtype="<u2")
        s_bytes = np.ascontiguousarray(s_canon, dtype="<f4")
        amv = memoryview(a_bytes).cast("B")
        smv = memoryview(s_bytes).cast("B")
        for i in range(m):
            c1 = zlib.crc32(smv[i * sb : (i + 1) * sb], zlib.crc32(amv[i * ab : (i + 1) * ab])) & 0xFFFFFFFF
            c2 = zlib.adler32(smv[i * sb : (i + 1) * sb], zlib.adler32(amv[i * ab : (i + 1) * ab])) & 0xFFFFFFFF
            keys[lo + i] = (np.uint64(c1) << np.uint64(32)) | np.uint64(c2)
    return keys


def _split_root_disjoint(k1, k2, max_t1, max_t2, rng, hold_max=1024, hold_frac=0.10):
    """Split T1 and T2 indices by shared root-board key so ZERO holdout root boards
    appear in either T1-train or T2-train."""
    all_keys = np.unique(np.concatenate([k1, k2])) if (len(k1) or len(k2)) else np.zeros(0, dtype=np.uint64)
    if len(all_keys) <= 1:
        tr1 = np.arange(len(k1), dtype=np.int64)
        ho1 = tr1
        tr2 = np.arange(len(k2), dtype=np.int64)
        ho2 = tr2
        return tr1, ho1, tr2, ho2

    perm_keys = all_keys[rng.permutation(len(all_keys))]
    n_hold_keys = max(1, int(round(len(perm_keys) * hold_frac)))
    if n_hold_keys >= len(perm_keys):
        n_hold_keys = max(1, len(perm_keys) // 5)
    hold_keys = perm_keys[:n_hold_keys]

    in_ho1 = np.isin(k1, hold_keys)
    in_ho2 = np.isin(k2, hold_keys)

    # Guarantee non-empty train & hold in both tiers whenever that tier has >= 2 distinct root keys
    u1 = np.unique(k1)
    u2 = np.unique(k2)
    if len(u1) >= 2 and (not in_ho1.any() or in_ho1.all()):
        hold_set = set(hold_keys.tolist())
        if not in_ho1.any():
            hold_set.add(int(u1[0]))
        if all(int(k) in hold_set for k in u1):
            hold_set.discard(int(u1[-1]))
        hold_keys = np.array(sorted(hold_set), dtype=np.uint64)
        in_ho1 = np.isin(k1, hold_keys)
        in_ho2 = np.isin(k2, hold_keys)
    if len(u2) >= 2 and (not in_ho2.any() or in_ho2.all()):
        hold_set = set(hold_keys.tolist())
        if not in_ho2.any():
            # Pick a key in u2 that does not empty T1 train
            for cand in u2:
                cand_i = int(cand)
                if len(u1) < 2 or any(int(k) != cand_i and int(k) not in hold_set for k in u1):
                    hold_set.add(cand_i)
                    break
        if all(int(k) in hold_set for k in u2):
            hold_set.discard(int(u2[-1]))
        hold_keys = np.array(sorted(hold_set), dtype=np.uint64)
        in_ho1 = np.isin(k1, hold_keys)
        in_ho2 = np.isin(k2, hold_keys)

    tr1_pool = np.nonzero(~in_ho1)[0]
    ho1_pool = np.nonzero(in_ho1)[0]
    tr2_pool = np.nonzero(~in_ho2)[0]
    ho2_pool = np.nonzero(in_ho2)[0]

    def _cap(arr, lim):
        if lim and len(arr) > lim:
            pick = rng.choice(len(arr), size=lim, replace=False)
            pick.sort()
            return arr[pick]
        return arr

    tr1_idx = _cap(tr1_pool, max_t1)
    ho1_idx = _cap(ho1_pool, hold_max)
    tr2_idx = _cap(tr2_pool, max_t2)
    ho2_idx = _cap(ho2_pool, hold_max)

    # Strict zero-leakage invariant across BOTH tiers
    tr_root_set = set(k1[tr1_idx].tolist()) | set(k2[tr2_idx].tolist())
    ho_root_set = set(k1[ho1_idx].tolist()) | set(k2[ho2_idx].tolist())
    assert len(tr_root_set & ho_root_set) == 0, (
        f"Root-board leakage detected between train and holdout: {len(tr_root_set & ho_root_set)} shared roots"
    )
    return tr1_idx, ho1_idx, tr2_idx, ho2_idx


def _load_warmup_data(data_dirs, max_t1, max_t2, seed, dev, slots):
    rng = np.random.default_rng(seed)

    # 1. Load T2 records (required)
    t2_recs, t2_kids = L.load_t2(data_dirs, sub="t2", n_scalars=SL.N_SCALARS)
    if len(t2_recs) == 0:
        raise RuntimeError(f"No T2 records found in --data {data_dirs}")

    # Prefer 1-point records when available (always overwritten to clean (1,1) for teacher anyway)
    m2_1pt = _is_1pt_scalars(t2_recs["rscal"]) & _is_1pt_scalars(t2_recs["nscal"])
    if int(m2_1pt.sum()) >= min(64, len(t2_recs)):
        t2_recs, t2_kids = _slice_t2(t2_recs, t2_kids, np.nonzero(m2_1pt)[0])

    # 2. Load T1 turn-start records (or fall back to T2 roots if t1/ is absent)
    t1_dirs = [os.path.join(d, "t1") for d in data_dirs if glob.glob(os.path.join(d, "t1", "chunk_*.bin"))]
    if t1_dirs:
        t1_recs, _, _ = SL.load_chunks(t1_dirs, max_records=None, holdout_every=0, n_scalars=SL.N_SCALARS)
        if len(t1_recs) > 0:
            turn_mask = L.turn_records(t1_recs)
            if bool(turn_mask.any()):
                t1_recs = t1_recs[turn_mask]
    else:
        t1_recs = np.zeros(0, dtype=SL.REC_DTYPE)

    if len(t1_recs) == 0:
        t1_recs = _t1_from_t2_roots(t2_recs)

    m1_1pt = _is_1pt_scalars(t1_recs["scalars"])
    if int(m1_1pt.sum()) >= min(64, len(t1_recs)):
        t1_recs = t1_recs[m1_1pt]

    # 3. Root-board-disjoint train/holdout split shared across BOTH T1 and T2
    k1 = _root_board_keys(t1_recs["active"], t1_recs["n_active"], t1_recs["scalars"])
    k2 = _root_board_keys(t2_recs["ract"], t2_recs["rn"], t2_recs["rscal"])
    tr1_idx, ho1_idx, tr2_idx, ho2_idx = _split_root_disjoint(k1, k2, max_t1, max_t2, rng)

    tr1_recs = np.ascontiguousarray(t1_recs[tr1_idx])
    ho1_recs = np.ascontiguousarray(t1_recs[ho1_idx])
    tr2_recs, tr2_kids = _slice_t2(t2_recs, t2_kids, tr2_idx)
    ho2_recs, ho2_kids = _slice_t2(t2_recs, t2_kids, ho2_idx)

    ds_tr1 = SL.SparseSet(tr1_recs, dev)
    ds_ho1 = SL.SparseSet(ho1_recs, dev)
    ds_tr2 = L.T2Set(tr2_recs, tr2_kids, dev, slots=slots)
    ds_ho2 = L.T2Set(ho2_recs, ho2_kids, dev, slots=slots)
    return ds_tr1, ds_ho1, ds_tr2, ds_ho2


# ---------------------------------------------------------------------------
# Distillation losses & sampling
# ---------------------------------------------------------------------------
def _bce_excess(logit, target, weight=None):
    """KL(Bernoulli(target) || Bernoulli(sigmoid(logit))) >= 0.
    Identical gradient to `binary_cross_entropy_with_logits`, zero at exact match."""
    logit_f = logit.float()
    y = target.float().clamp(1e-6, 1.0 - 1e-6)
    per = F.binary_cross_entropy_with_logits(logit_f, y, reduction="none") + (
        y * torch.log(y) + (1.0 - y) * torch.log(1.0 - y)
    )
    if weight is None:
        return per.mean()
    w = weight.float()
    return (per * w).sum() / w.sum().clamp(min=1e-6)


def _policy_kl(logit_s, logit_t, rec_of, kcell, flat, batch_size):
    """Per-active-cell KL(softmax(logit_t) || softmax(logit_s)) over valid offered kids."""
    if len(flat) == 0:
        return logit_s.float().sum() * 0.0
    lg_s = logit_s[rec_of, flat].float()
    lg_t = logit_t[rec_of, flat].float()
    group = rec_of * SL.CELLS + kcell
    ng = batch_size * SL.CELLS
    log_p_t = L.group_log_softmax(lg_t, group, ng)
    log_p_s = L.group_log_softmax(lg_s, group, ng)
    p_t = torch.exp(log_p_t)
    n_cells = (torch.zeros(ng, device=lg_s.device).index_add_(0, group, torch.ones_like(p_t)) > 0).sum().clamp(min=1)
    return (p_t * (log_p_t - log_p_s)).sum() / n_cells


def _stratified_mp_xy(n, device, gen):
    """Stratified uniform sample of `n` pairs from the 8 non-1pt pairs in `{1, 2, 3}^2 \\ {(1, 1)}`."""
    if n <= 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty
    m = len(MP_PAIRS_NON_1PT)
    reps = (n + m - 1) // m
    idx = torch.arange(m, dtype=torch.long).repeat(reps)[:n]
    idx = idx[torch.randperm(n, generator=gen)]
    mp_x_tbl = torch.tensor([p[0] for p in MP_PAIRS_NON_1PT], dtype=torch.long)
    mp_y_tbl = torch.tensor([p[1] for p in MP_PAIRS_NON_1PT], dtype=torch.long)
    return mp_x_tbl[idx].to(device), mp_y_tbl[idx].to(device)


def _split_paired_counts(batch_size, anchor_1pt_frac):
    """Split `batch_size` into `(n_1pt, n_mp)` counts for paired contrastive 1-pt + MP training."""
    frac = float(anchor_1pt_frac)
    if frac <= 0.0:
        return 0, batch_size
    if frac >= 1.0:
        return batch_size, 0
    if batch_size == 1:
        return (1, 0) if frac >= 0.5 else (0, 1)
    n_1pt = max(1, min(batch_size - 1, int(round(batch_size * frac))))
    return n_1pt, batch_size - n_1pt


# ---------------------------------------------------------------------------
# Strict post-warmup verification (held-out boards + ONNX Runtime CPU parity)
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_warmup(
    dst_dir,
    cfg,
    trunk_t,
    t2_t,
    trunk_s,
    t2_s,
    ds_ho1,
    ds_ho2,
    dev,
    bn_ref_stats=None,
    onnx_tol=1e-5,
):
    """Evaluate held-out 1-pt fidelity, full 3x3 MP match_equity accuracy, ONNX CPU parity,
    BN stat invariance, and `bootstrap_match_equity == false`."""
    trunk_t.eval()
    t2_t.eval()
    trunk_s.eval()
    t2_s.eval()

    use_root_v1 = (not cfg["t1_trunk"]) and (cfg["lview"] or cfg["t1_from_t2"])
    use_trunk_v1 = not use_root_v1

    # 1. Verify BN running stats did not drift if reference provided
    max_bn_drift = 0.0
    if bn_ref_stats is not None:
        for name, mod in list(trunk_s.named_modules()) + list(t2_s.named_modules()):
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                key = ("trunk" if mod in set(trunk_s.modules()) else "t2", name)
                if key in bn_ref_stats:
                    rm0, rv0 = bn_ref_stats[key]
                    max_bn_drift = max(
                        max_bn_drift,
                        float((mod.running_mean.detach().cpu() - rm0).abs().max().item()),
                        float((mod.running_var.detach().cpu() - rv0).abs().max().item()),
                    )
        if max_bn_drift > 0.0:
            raise RuntimeError(f"BatchNorm running stats drifted during warmup: max_drift={max_bn_drift}")

    # 2. Precompute frozen teacher 1-pt predictions on held-out T1 and T2 boards
    n1 = len(ds_ho1)
    n2 = ds_ho2.n
    eval_bs = 256

    t1_p_node = []
    t1_p_pos = []
    t1_p_trunk = []
    for lo in range(0, n1, eval_bs):
        hi = min(lo + eval_bs, n1)
        idx = torch.arange(lo, hi, device=dev)
        x1_1pt = overwrite_mp_scalars_dense(ds_ho1.dense(idx), 1, 1)
        if use_trunk_v1:
            h1_t, vt = trunk_t(x1_1pt)
            t1_p_trunk.append(torch.sigmoid(vt.float()))
        else:
            h1_t = trunk_t.forward_trunk(x1_1pt)
        if cfg["lview"] or cfg["t1_from_t2"]:
            vn_t, vp_t = t2_t.forward_root(h1_t, x1_1pt)
            t1_p_node.append(torch.sigmoid(vn_t.float()))
            if vp_t is not None:
                t1_p_pos.append(torch.sigmoid(vp_t.float()))

    t1_p_node_all = torch.cat(t1_p_node) if t1_p_node else None
    t1_p_pos_all = torch.cat(t1_p_pos) if t1_p_pos else None
    t1_p_trunk_all = torch.cat(t1_p_trunk) if t1_p_trunk else None
    t1_primary_t = (
        t1_p_trunk_all
        if use_trunk_v1
        else (t1_p_pos_all if (cfg["lview"] and not cfg["t1_node"]) else t1_p_node_all)
    )

    t2_p_node = []
    t2_p_kid = []
    t2_pol_kl_1pt_num = 0.0
    t2_pol_kl_1pt_den = 0.0
    t2_e_mse_1pt_sum = 0.0
    t2_e_mse_1pt_cnt = 0
    t2_vnode_err_1pt = []
    t2_vkid_err_1pt = []

    for lo in range(0, n2, eval_bs):
        hi = min(lo + eval_bs, n2)
        idx = torch.arange(lo, hi, device=dev)
        rx_1pt = overwrite_mp_scalars_dense(ds_ho2.rx(idx), 1, 1)
        nx_1pt = overwrite_mp_scalars_dense(ds_ho2.nx(idx), 1, 1)
        h_t = trunk_t.forward_trunk(rx_1pt)
        lg_t, vl_t, vn_t, ex_t = t2_t(h_t, nx_1pt)

        h_s = trunk_s.forward_trunk(rx_1pt)
        lg_s, vl_s, vn_s, ex_s = t2_s(h_s, nx_1pt)

        pn_t = torch.sigmoid(vn_t.float())
        pn_s = torch.sigmoid(vn_s.float())
        t2_p_node.append(pn_t)
        t2_vnode_err_1pt.append((pn_s - pn_t).abs())

        rec_of, kid = ds_ho2.batch(idx)
        if len(kid) > 0:
            flat = ds_ho2.kflat[kid].long()
            kcell = ds_ho2.kcell[kid].long()
            pk_t = torch.sigmoid(vl_t[rec_of, flat].float())
            pk_s = torch.sigmoid(vl_s[rec_of, flat].float())
            t2_p_kid.append(pk_t)
            t2_vkid_err_1pt.append((pk_s - pk_t).abs())

            group = rec_of * SL.CELLS + kcell
            ng = (hi - lo) * SL.CELLS
            log_p_t = L.group_log_softmax(lg_t[rec_of, flat].float(), group, ng)
            log_p_s = L.group_log_softmax(lg_s[rec_of, flat].float(), group, ng)
            p_t = torch.exp(log_p_t)
            n_cells = float((torch.zeros(ng, device=dev).index_add_(0, group, torch.ones_like(p_t)) > 0).sum().item())
            if n_cells > 0:
                t2_pol_kl_1pt_num += float((p_t * (log_p_t - log_p_s)).sum().item())
                t2_pol_kl_1pt_den += n_cells

        if cfg["lview"]:
            diff_e = (ex_s[:, 1].float() - ex_t[:, 1].float()).pow(2)
            t2_e_mse_1pt_sum += float(diff_e.sum().item())
            t2_e_mse_1pt_cnt += int(diff_e.numel())

    t2_p_node_all = torch.cat(t2_p_node) if t2_p_node else None
    t2_p_kid_all = torch.cat(t2_p_kid) if t2_p_kid else None

    # 3. Full 3x3 (x, y) table on held-out T1 and T2 boards
    grid = {}
    t1_1pt_metrics = {}
    for x, y in MP_PAIRS_ALL:
        t1_preds_primary = []
        t1_preds_node = []
        t1_preds_pos = []
        for lo in range(0, n1, eval_bs):
            hi = min(lo + eval_bs, n1)
            idx = torch.arange(lo, hi, device=dev)
            x1_xy = overwrite_mp_scalars_dense(ds_ho1.dense(idx), x, y)
            if use_trunk_v1:
                h1_s, vs = trunk_s(x1_xy)
                p_tr = torch.sigmoid(vs.float())
                t1_preds_primary.append(p_tr)
            else:
                h1_s = trunk_s.forward_trunk(x1_xy)
            if cfg["lview"] or cfg["t1_from_t2"]:
                vn_s, vp_s = t2_s.forward_root(h1_s, x1_xy)
                pn = torch.sigmoid(vn_s.float())
                t1_preds_node.append(pn)
                if vp_s is not None:
                    pp = torch.sigmoid(vp_s.float())
                    t1_preds_pos.append(pp)
                if not use_trunk_v1:
                    t1_preds_primary.append(pp if (cfg["lview"] and not cfg["t1_node"]) else pn)

        p1_primary = torch.cat(t1_preds_primary)
        exact1_primary = match_equity_xy(x, y, t1_primary_t)
        t1_mae = float((p1_primary - exact1_primary).abs().mean().item())

        t1_node_mae = None
        t1_pos_mae = None
        if t1_preds_node and t1_p_node_all is not None:
            p1_n = torch.cat(t1_preds_node)
            t1_node_mae = float((p1_n - match_equity_xy(x, y, t1_p_node_all)).abs().mean().item())
        if t1_preds_pos and t1_p_pos_all is not None:
            p1_p = torch.cat(t1_preds_pos)
            t1_pos_mae = float((p1_p - match_equity_xy(x, y, t1_p_pos_all)).abs().mean().item())

        # Also check T2 v_node and v_kid at (x, y)
        t2_n_preds = []
        t2_k_preds = []
        for lo in range(0, n2, eval_bs):
            hi = min(lo + eval_bs, n2)
            idx = torch.arange(lo, hi, device=dev)
            rx_xy = overwrite_mp_scalars_dense(ds_ho2.rx(idx), x, y)
            nx_xy = overwrite_mp_scalars_dense(ds_ho2.nx(idx), x, y)
            h_s = trunk_s.forward_trunk(rx_xy)
            _, vl_s, vn_s, _ = t2_s(h_s, nx_xy)
            t2_n_preds.append(torch.sigmoid(vn_s.float()))
            rec_of, kid = ds_ho2.batch(idx)
            if len(kid) > 0:
                flat = ds_ho2.kflat[kid].long()
                t2_k_preds.append(torch.sigmoid(vl_s[rec_of, flat].float()))
        t2_n_mae = float((torch.cat(t2_n_preds) - match_equity_xy(x, y, t2_p_node_all)).abs().mean().item())
        t2_k_mae = (
            float((torch.cat(t2_k_preds) - match_equity_xy(x, y, t2_p_kid_all)).abs().mean().item())
            if t2_k_preds and t2_p_kid_all is not None
            else 0.0
        )

        grid[f"{x},{y}"] = {
            "x": x,
            "y": y,
            "mean_pred": float(p1_primary.mean().item()),
            "mean_exact": float(exact1_primary.mean().item()),
            "t1_mae": t1_mae,
            "t1_v_node_mae": t1_node_mae,
            "t1_v_pos_mae": t1_pos_mae,
            "t2_v_node_mae": t2_n_mae,
            "t2_v_kid_mae": t2_k_mae,
        }
        if x == 1 and y == 1:
            t1_1pt_metrics = {
                "t1_mae": t1_mae,
                "t1_v_node_mae": t1_node_mae if t1_node_mae is not None else t1_mae,
                "t1_v_pos_mae": t1_pos_mae,
            }

    mp_t1_maes = [grid[f"{x},{y}"]["t1_mae"] for x, y in MP_PAIRS_NON_1PT]
    mp_t2_node_maes = [grid[f"{x},{y}"]["t2_v_node_mae"] for x, y in MP_PAIRS_NON_1PT]
    mp_t2_kid_maes = [grid[f"{x},{y}"]["t2_v_kid_mae"] for x, y in MP_PAIRS_NON_1PT]

    one_pt = {
        "t1_mae": t1_1pt_metrics["t1_mae"],
        "t1_v_node_mae": t1_1pt_metrics["t1_v_node_mae"],
        "t1_v_pos_mae": t1_1pt_metrics["t1_v_pos_mae"],
        "t2_v_node_mae": float(torch.cat(t2_vnode_err_1pt).mean().item()) if t2_vnode_err_1pt else 0.0,
        "t2_v_kid_mae": float(torch.cat(t2_vkid_err_1pt).mean().item()) if t2_vkid_err_1pt else 0.0,
        "t2_policy_kl": (t2_pol_kl_1pt_num / t2_pol_kl_1pt_den) if t2_pol_kl_1pt_den > 0 else 0.0,
        "t2_energy_mse": (t2_e_mse_1pt_sum / t2_e_mse_1pt_cnt) if t2_e_mse_1pt_cnt > 0 else None,
    }

    # 4. Assert metadata: bootstrap_match_equity MUST be false/absent, n_scalars == 22, no opt.pt
    lat_path = os.path.join(dst_dir, "lattice.json")
    meta_path = os.path.join(dst_dir, "meta.json")
    lat_json = _load_json_if_exists(lat_path)
    meta_json = _load_json_if_exists(meta_path)
    if lat_json.get("bootstrap_match_equity", False):
        raise RuntimeError(f"lattice.json still has bootstrap_match_equity=True: {lat_json}")
    if meta_json.get("bootstrap_match_equity", False):
        raise RuntimeError(f"meta.json still has bootstrap_match_equity=True: {meta_json}")
    if int(lat_json.get("n_scalars", -1)) != SL.N_SCALARS:
        raise RuntimeError(f"lattice.json n_scalars={lat_json.get('n_scalars')}, expected {SL.N_SCALARS}")
    if os.path.exists(os.path.join(dst_dir, "opt.pt")):
        raise RuntimeError("dst checkpoint must not contain stale opt.pt")

    # 5. ONNX Runtime CPU parity check (tier1.onnx + tier2.onnx vs PyTorch CPU)
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    t1_sess = ort.InferenceSession(os.path.join(dst_dir, "tier1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    t2_sess = ort.InferenceSession(os.path.join(dst_dir, "tier2.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    rscal_in = [inp for inp in t1_sess.get_inputs() if inp.name == "rscal"][0]
    nscal_in = [inp for inp in t2_sess.get_inputs() if inp.name == "nscal"][0]
    if rscal_in.shape[-1] != SL.N_SCALARS or nscal_in.shape[-1] != SL.N_SCALARS:
        raise RuntimeError(f"ONNX scalar width mismatch: rscal={rscal_in.shape}, nscal={nscal_in.shape}")

    net1_cpu_sd = {k: v.detach().cpu().clone() for k, v in trunk_s.net.state_dict().items()}
    t2_cpu_sd = {k: v.detach().cpu().clone() for k, v in t2_s.state_dict().items()}
    _, trunk_cpu, t2_cpu = _build_models_22(cfg, net1_cpu_sd, t2_cpu_sd, torch.device("cpu"))
    trunk_cpu.eval()
    t2_cpu.eval()
    t1_export_mod = L.Tier1Export(
        trunk_cpu,
        None if cfg["t1_trunk"] else (t2_cpu if (cfg["t1_from_t2"] or t2_cpu.lview) else None),
        not cfg["t1_node"],
    ).eval()
    t2_export_mod = L.Tier2Export(t2_cpu).eval()

    b_chk = min(16, n2)
    idx_chk = torch.arange(b_chk, device=dev)
    ridx_np = ds_ho2.ract[idx_chk].cpu().numpy().astype(np.int32)
    nidx_np = ds_ho2.nact[idx_chk].cpu().numpy().astype(np.int32)
    rscal_np = ds_ho2.rscal[idx_chk].cpu().numpy().astype(np.float32).copy()
    nscal_np = ds_ho2.nscal[idx_chk].cpu().numpy().astype(np.float32).copy()
    # Tag rows across all 9 (x, y) pairs (preserving existing sc[:, 16] spawn_locked)
    # so ONNX parity tests both 1-pt and MP!
    xs_chk = np.array([MP_PAIRS_ALL[i % len(MP_PAIRS_ALL)][0] for i in range(b_chk)], dtype=np.int32)
    ys_chk = np.array([MP_PAIRS_ALL[i % len(MP_PAIRS_ALL)][1] for i in range(b_chk)], dtype=np.int32)
    mp6_chk = encode_mp_scalars_np(xs_chk, ys_chk, spawn_locked=0)
    rscal_np[:, 17:22] = mp6_chk[:, 1:]
    nscal_np[:, 17:22] = mp6_chk[:, 1:]

    ridx_t = torch.from_numpy(ridx_np)
    rscal_t = torch.from_numpy(rscal_np)
    nidx_t = torch.from_numpy(nidx_np)
    nscal_t = torch.from_numpy(nscal_np)

    v1_pt, h_pt = t1_export_mod(ridx_t, rscal_t)
    v1_ort, h_ort = t1_sess.run(None, {"ridx": ridx_np, "rscal": rscal_np})
    assert np.isfinite(v1_ort).all() and np.isfinite(h_ort).all()

    hidx_np = np.arange(b_chk, dtype=np.int32)
    rec_of_c, kid_c = ds_ho2.batch(idx_chk)
    if len(kid_c) > 0:
        flat_c = ds_ho2.kflat[kid_c].cpu().numpy().astype(np.int32)
        rec_c = rec_of_c.cpu().numpy().astype(np.int32)
        kid_flat_np = (rec_c * SL.CELLS * t2_cpu.slots + flat_c).astype(np.int32)
    else:
        kid_flat_np = np.arange(b_chk, dtype=np.int32) * (SL.CELLS * t2_cpu.slots)

    t2_pt = t2_export_mod(h_pt, torch.from_numpy(hidx_np), nidx_t, nscal_t, torch.from_numpy(kid_flat_np))
    # Feed exact same fp16 `h_pt` to isolate tier2 parity from 1-ULP fp16 rounding in `h`,
    # and also run end-to-end with `h_ort` to verify finite execution.
    h_pt_np = h_pt.numpy()
    t2_ort_same_h = t2_sess.run(
        None,
        {"hs": h_pt_np, "hidx": hidx_np, "nidx": nidx_np, "nscal": nscal_np, "kid": kid_flat_np},
    )
    t2_ort_e2e = t2_sess.run(
        None,
        {"hs": h_ort, "hidx": hidx_np, "nidx": nidx_np, "nscal": nscal_np, "kid": kid_flat_np},
    )
    for arr in t2_ort_same_h + t2_ort_e2e:
        assert np.isfinite(arr).all()

    onnx_diffs = {
        "v1": float(np.max(np.abs(v1_pt.numpy() - v1_ort))),
        "h_fp16": float(np.max(np.abs(h_pt_np.astype(np.float32) - h_ort.astype(np.float32)))),
        "logit": float(np.max(np.abs(t2_pt[0].numpy() - t2_ort_same_h[0]))),
        "value": float(np.max(np.abs(t2_pt[1].numpy() - t2_ort_same_h[1]))),
        "v2": float(np.max(np.abs(t2_pt[2].numpy() - t2_ort_same_h[2]))),
    }
    unbounded_scales = {
        "logit": float(np.max(np.abs(t2_pt[0].numpy()))) if t2_pt[0].numel() else 1.0,
    }
    if len(t2_pt) >= 4 and len(t2_ort_same_h) >= 4:
        onnx_diffs["energy"] = float(np.max(np.abs(t2_pt[3].numpy() - t2_ort_same_h[3])))
        unbounded_scales["energy"] = float(np.max(np.abs(t2_pt[3].numpy()))) if t2_pt[3].numel() else 1.0

    # Strict <= onnx_tol on bounded probabilities ("v1", "value", "v2"); scale-aware tolerance
    # on unbounded fp32 heads ("logit", "energy") where magnitude can reach ~30+ (add_mp_scalars.py pattern).
    prob_keys = ("v1", "value", "v2")
    onnx_prob_max_diff = max(onnx_diffs[k] for k in prob_keys)
    onnx_max_diff = max(onnx_diffs[k] for k in onnx_diffs if k != "h_fp16")
    if not np.isfinite(onnx_max_diff) or onnx_prob_max_diff > onnx_tol:
        raise RuntimeError(f"ONNX CPU prob parity FAILED (tol={onnx_tol}): {onnx_diffs}")
    for uk, scale in unbounded_scales.items():
        u_tol = max(10.0 * onnx_tol, onnx_tol * max(1.0, scale))
        if onnx_diffs[uk] > u_tol:
            raise RuntimeError(
                f"ONNX CPU {uk} parity FAILED (diff={onnx_diffs[uk]:.3e} > tol={u_tol:.3e}, "
                f"abs_max={scale:.3f}): {onnx_diffs}"
            )
    if not np.allclose(h_pt_np.astype(np.float32), h_ort.astype(np.float32), rtol=2e-3, atol=4e-3):
        raise RuntimeError(f"ONNX tier1 fp16 trunk h parity FAILED: max_diff={onnx_diffs['h_fp16']}")

    report = {
        "n_hold_t1": n1,
        "n_hold_t2": n2,
        "one_pt": one_pt,
        "grid": grid,
        "mp_t1_mae_mean": float(np.mean(mp_t1_maes)),
        "mp_t1_mae_max": float(np.max(mp_t1_maes)),
        "mp_t2_node_mae_mean": float(np.mean(mp_t2_node_maes)),
        "mp_t2_kid_mae_mean": float(np.mean(mp_t2_kid_maes)),
        "mp_t2_kid_mae_max": float(np.max(mp_t2_kid_maes)),
        "max_bn_drift": max_bn_drift,
        "onnx_diffs": onnx_diffs,
        "onnx_prob_max_diff": onnx_prob_max_diff,
        "onnx_max_diff": onnx_max_diff,
        "bootstrap_match_equity": bool(lat_json.get("bootstrap_match_equity", False)),
    }
    return report


def _print_verify_report(rep):
    op = rep["one_pt"]
    print("\n=== Post-Warmup Held-Out Verification ===", flush=True)
    pos_str = f" v_pos_mae={op['t1_v_pos_mae']:.5f}" if op["t1_v_pos_mae"] is not None else ""
    e_str = f" e_mse={op['t2_energy_mse']:.6f}" if op["t2_energy_mse"] is not None else ""
    print(
        f"1-pt (1,1) vs teacher [n_t1={rep['n_hold_t1']}, n_t2={rep['n_hold_t2']}]: "
        f"t1_v_node_mae={op['t1_v_node_mae']:.5f}{pos_str} "
        f"t2_v_node_mae={op['t2_v_node_mae']:.5f} t2_v_kid_mae={op['t2_v_kid_mae']:.5f} "
        f"pol_kl={op['t2_policy_kl']:.6f}{e_str}",
        flush=True,
    )
    print("3x3 (pts_left_me, pts_left_opp) table:", flush=True)
    print("  (x,y) | mean_pred | mean_exact |  t1_mae | t2_node_mae | t2_kid_mae", flush=True)
    for x, y in MP_PAIRS_ALL:
        r = rep["grid"][f"{x},{y}"]
        print(
            f"  ({x},{y}) |   {r['mean_pred']:.5f} |    {r['mean_exact']:.5f} | {r['t1_mae']:.5f} |     {r['t2_v_node_mae']:.5f} |    {r['t2_v_kid_mae']:.5f}",
            flush=True,
        )
    print(
        f"MP (8 non-1pt pairs) summary: t1_mae_mean={rep['mp_t1_mae_mean']:.5f} (max={rep['mp_t1_mae_max']:.5f}) "
        f"t2_node_mae_mean={rep['mp_t2_node_mae_mean']:.5f} "
        f"t2_kid_mae_mean={rep['mp_t2_kid_mae_mean']:.5f} (max={rep['mp_t2_kid_mae_max']:.5f})",
        flush=True,
    )
    print(
        f"ONNX CPU parity: prob_max={rep['onnx_prob_max_diff']:.2e} max_all={rep['onnx_max_diff']:.2e} "
        f"{rep['onnx_diffs']} | bn_drift={rep['max_bn_drift']:.1e} | "
        f"bootstrap_match_equity={rep['bootstrap_match_equity']}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main warmup pipeline
# ---------------------------------------------------------------------------
def warmup_checkpoint(
    src_dir,
    dst_dir,
    data_dirs,
    device="auto",
    steps=300,
    batch=256,
    lr=3e-4,
    mp_lr_mult=10.0,
    anchor_1pt_frac=0.33,
    policy_kl_weight=1.0,
    energy_mse_weight=0.5,
    feat_anchor_weight=0.5,
    max_t1=12000,
    max_t2=12000,
    seed=42,
    wd=0.0,
    verify=False,
    onnx_tol=1e-5,
):
    src_abs = os.path.realpath(src_dir)
    dst_abs = os.path.realpath(dst_dir)
    try:
        common = os.path.commonpath([src_abs, dst_abs])
    except ValueError:
        common = None
    if dst_abs == src_abs or common in (src_abs, dst_abs):
        raise ValueError(
            f"Refusing overlapping --src ({src_abs}) and --dst ({dst_abs}); "
            f"--dst must be disjoint from --src (neither equal nor nested)"
        )
    if os.path.exists(dst_abs):
        if not os.path.isdir(dst_abs) or os.listdir(dst_abs):
            raise FileExistsError(f"Output path already exists and is non-empty: {dst_abs}")
    if not (0.0 <= anchor_1pt_frac <= 1.0):
        raise ValueError(f"--anchor-1pt-frac must be in [0, 1], got {anchor_1pt_frac}")
    if steps < 1:
        raise ValueError(f"--steps must be >= 1, got {steps}")

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device == "cpu":
        dev = torch.device("cpu")
    elif device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available")
        dev = torch.device("cuda")
    else:
        raise ValueError(f"Unsupported --device {device!r}")

    cfg = _detect_checkpoint_config(src_abs)
    saved_globals = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    stage_dir = None
    try:
        SL.NORM = cfg["norm"]
        SL.GPOOL = cfg["gpool"]
        SL.GPOOL_SE = cfg["gpool_se"]

        torch.manual_seed(seed)
        np.random.seed(seed)

        t0 = time.time()
        sd_net = torch.load(os.path.join(src_abs, "net.pt"), map_location="cpu", weights_only=False)
        sd_t2 = torch.load(os.path.join(src_abs, "t2.pt"), map_location="cpu", weights_only=False)

        # Frozen teacher and trainable student
        net1_t, trunk_t, t2_t = _build_models_22(cfg, sd_net, sd_t2, dev)
        net1_t.eval()
        trunk_t.eval()
        t2_t.eval()
        for p in list(trunk_t.parameters()) + list(t2_t.parameters()):
            p.requires_grad_(False)

        net1_s, trunk_s, t2_s = _build_models_22(cfg, copy.deepcopy(sd_net), copy.deepcopy(sd_t2), dev)
        net1_s.train()
        trunk_s.train()
        t2_s.train()
        n_bn_t = _freeze_all_bn(trunk_s)
        n_bn_2 = _freeze_all_bn(t2_s)
        # Freeze ehead parameters: ehead is energy_detach=True and match-score invariant;
        # gradients still flow through ehead into T2 features to anchor energy invariance.
        if hasattr(t2_s, "ehead"):
            t2_s.ehead.eval()
            for p in t2_s.ehead.parameters():
                p.requires_grad_(False)

        # Snapshot initial BN running stats for strict invariance verification
        bn_ref_stats = {}
        for tag, root_mod in (("trunk", trunk_s), ("t2", t2_s)):
            for name, mod in root_mod.named_modules():
                if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                    bn_ref_stats[(tag, name)] = (
                        mod.running_mean.detach().cpu().clone(),
                        mod.running_var.detach().cpu().clone(),
                    )

        ds_tr1, ds_ho1, ds_tr2, ds_ho2 = _load_warmup_data(
            data_dirs, max_t1=max_t1, max_t2=max_t2, seed=seed, dev=dev, slots=t2_s.slots
        )

        # Pre-calibrate teacher energy variance on ds_tr2 so loss_energy is scale-invariant
        # (real board10 conv3x3_pool energy has std ~15, var ~250-350 vs ~0.2 in tiny models).
        e_var = 1.0
        if cfg["lview"] and energy_mse_weight > 0.0:
            with torch.no_grad():
                n_cal = min(ds_tr2.n, 1024)
                cal_idx = torch.linspace(0, ds_tr2.n - 1, steps=n_cal, dtype=torch.long).to(dev)
                e_vals = []
                for lo in range(0, n_cal, 256):
                    sub = cal_idx[lo : lo + 256]
                    rx_c = overwrite_mp_scalars_dense(ds_tr2.rx(sub), 1, 1)
                    nx_c = overwrite_mp_scalars_dense(ds_tr2.nx(sub), 1, 1)
                    h_c = trunk_t.forward_trunk(rx_c)
                    _, _, _, ex_c = t2_t(h_c, nx_c)
                    t2_t.last_y = None
                    e_vals.append(ex_c[:, 1].float())
                e_var = max(1.0, float(torch.cat(e_vals).var(unbiased=False).item()))

        print(
            f"warmup_mp_equity: src={src_abs} dev={dev} arch=({cfg['t1_arch']}, {cfg['t2_arch']}) "
            f"N={SL.N} lv_slots={t2_s.slots} bn_frozen={n_bn_t + n_bn_2} e_var={e_var:.2f} "
            f"t1={len(ds_tr1)}(ho={len(ds_ho1)}) t2={ds_tr2.n}(ho={ds_ho2.n}) "
            f"steps={steps} batch={batch} lr={lr} mp_lr_mult={mp_lr_mult} anchor_1pt={anchor_1pt_frac}",
            flush=True,
        )

        # Dual AdamW: exact mp_lr_mult * lr on the 6 MP scalar slices of stem.0.weight and inp.0.weight
        (stem_lo, stem_hi), (t2_lo, t2_hi) = _mp_slice_bounds(net1_s, t2_s)
        stem_w = net1_s.stem[0].weight
        t2_w = t2_s.inp[0].weight
        mp_stem_p = nn.Parameter(stem_w.detach()[:, stem_lo:stem_hi].clone())
        mp_t2_p = nn.Parameter(t2_w.detach()[:, t2_lo:t2_hi].clone())

        net1_params = [p for p in net1_s.parameters() if p.requires_grad]
        t2_params = [p for p in t2_s.parameters() if p.requires_grad]
        base_params = net1_params + t2_params
        opt_base = torch.optim.AdamW(
            [
                {"params": net1_params, "lr": lr * 0.5, "weight_decay": wd},
                {"params": t2_params, "lr": lr, "weight_decay": wd},
            ]
        )
        opt_mp = torch.optim.AdamW([mp_stem_p, mp_t2_p], lr=lr * mp_lr_mult, weight_decay=0.0)

        warmup_steps = min(10, max(1, steps // 10))

        def _lr_factor(step_idx):
            if step_idx < warmup_steps:
                return float(step_idx + 1) / float(warmup_steps)
            if steps <= warmup_steps:
                return 1.0
            prog = float(step_idx - warmup_steps) / float(max(1, steps - warmup_steps))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_base = torch.optim.lr_scheduler.LambdaLR(opt_base, _lr_factor)
        sched_mp = torch.optim.lr_scheduler.LambdaLR(opt_mp, _lr_factor)

        use_root_v1 = (not cfg["t1_trunk"]) and (cfg["lview"] or cfg["t1_from_t2"])
        use_trunk_v1 = not use_root_v1

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 1009)
        log_every = max(1, steps // 10)
        last_stats = {}

        n_1pt, n_mp = _split_paired_counts(batch, anchor_1pt_frac)
        n_uniq = max(n_1pt, n_mp)
        ones_1pt = torch.ones(n_1pt, dtype=torch.long, device=dev)
        if n_1pt > 0 and n_mp > 0:
            w_1pt_val = min(2.5, max(1.0, float(n_mp) / float(n_1pt)))
            row_w = torch.cat(
                [
                    torch.full((n_1pt,), w_1pt_val, dtype=torch.float32, device=dev),
                    torch.ones(n_mp, dtype=torch.float32, device=dev),
                ],
                dim=0,
            )
        else:
            row_w = None

        # Snapshot initial sc[16] (spawn_locked) weight slices to guarantee bit-for-bit invariance
        init_stem_sl = stem_w.detach()[:, stem_lo].clone()
        init_t2_sl = t2_w.detach()[:, t2_lo].clone()

        # SWA over the final 25% of steps smooths minibatch noise across 1-pt & all 8 MP pairs for free.
        swa_start = int(0.75 * steps) if steps >= 20 else steps
        swa_count = 0
        swa_params = [p for p in base_params]
        swa_buf = None

        for step in range(steps):
            opt_base.zero_grad(set_to_none=True)
            opt_mp.zero_grad(set_to_none=True)

            # --- Paired contrastive T1 batch ---
            # Sample `n_uniq` boards once; teacher evaluates at clean (1, 1); student sees
            # `[:n_1pt]` at (1, 1) paired with `[:n_mp]` at stratified MP (x, y) on the SAME boards!
            b1_u = torch.randint(0, len(ds_tr1), (n_uniq,), generator=gen, device="cpu").to(dev)
            x1_raw = ds_tr1.dense(b1_u)
            x1_1pt = overwrite_mp_scalars_dense(x1_raw, 1, 1)

            with torch.no_grad():
                if use_trunk_v1:
                    h1_t, vt1 = trunk_t(x1_1pt)
                    p1_trunk_t = torch.sigmoid(vt1.float())
                else:
                    h1_t = trunk_t.forward_trunk(x1_1pt)
                    p1_trunk_t = None
                if cfg["lview"] or cfg["t1_from_t2"]:
                    vn1_t, vp1_t = t2_t.forward_root(h1_t, x1_1pt)
                    p1_node_t = torch.sigmoid(vn1_t.float())
                    p1_pos_t = torch.sigmoid(vp1_t.float()) if vp1_t is not None else None
                else:
                    p1_node_t = None
                    p1_pos_t = None

            x1_parts, xm1_parts, xo1_parts = [], [], []
            if n_1pt > 0:
                x1_parts.append(x1_1pt[:n_1pt])
                xm1_parts.append(ones_1pt)
                xo1_parts.append(ones_1pt)
            if n_mp > 0:
                xm1_mp, xo1_mp = _stratified_mp_xy(n_mp, dev, gen)
                x1_parts.append(overwrite_mp_scalars_dense(x1_raw[:n_mp], xm1_mp, xo1_mp))
                xm1_parts.append(xm1_mp)
                xo1_parts.append(xo1_mp)
            x1_in = torch.cat(x1_parts, dim=0)
            x1_me = torch.cat(xm1_parts, dim=0)
            x1_opp = torch.cat(xo1_parts, dim=0)

            def _cat_paired(t):
                if t is None:
                    return None
                ps = []
                if n_1pt > 0:
                    ps.append(t[:n_1pt])
                if n_mp > 0:
                    ps.append(t[:n_mp])
                return torch.cat(ps, dim=0)

            loss_t1 = torch.zeros((), device=dev)
            if use_trunk_v1:
                h1_s, vt1_s = trunk_s(x1_in)
                y1_trunk = match_equity_xy(x1_me, x1_opp, _cat_paired(p1_trunk_t))
                loss_t1 = loss_t1 + _bce_excess(vt1_s, y1_trunk, row_w)
            else:
                h1_s = trunk_s.forward_trunk(x1_in)

            if cfg["lview"] or cfg["t1_from_t2"]:
                vn1_s, vp1_s = t2_s.forward_root(h1_s, x1_in)
                y1_node = match_equity_xy(x1_me, x1_opp, _cat_paired(p1_node_t))
                l_n1 = _bce_excess(vn1_s, y1_node, row_w)
                if vp1_s is not None and p1_pos_t is not None:
                    y1_pos = match_equity_xy(x1_me, x1_opp, _cat_paired(p1_pos_t))
                    l_p1 = _bce_excess(vp1_s, y1_pos, row_w)
                    loss_t1 = loss_t1 + 0.5 * (l_n1 + l_p1)
                else:
                    loss_t1 = loss_t1 + l_n1

            loss_feat = (
                0.5 * F.mse_loss(h1_s[:n_1pt].float(), h1_t[:n_1pt].float())
                if (feat_anchor_weight > 0.0 and n_1pt > 0)
                else torch.zeros((), device=dev)
            )

            # --- Paired contrastive T2 batch ---
            b2_u = torch.randint(0, ds_tr2.n, (n_uniq,), generator=gen, device="cpu").to(dev)
            rx_raw = ds_tr2.rx(b2_u)
            nx_raw = ds_tr2.nx(b2_u)
            rx_1pt = overwrite_mp_scalars_dense(rx_raw, 1, 1)
            nx_1pt = overwrite_mp_scalars_dense(nx_raw, 1, 1)

            with torch.no_grad():
                h2_t = trunk_t.forward_trunk(rx_1pt)
                lg2_t_u, vl2_t_u, vn2_t_u, ex2_t_u = t2_t(h2_t, nx_1pt)
                y2_t = t2_t.last_y.detach()
                t2_t.last_y = None
                p2_node_t_u = torch.sigmoid(vn2_t_u.float())

            rx_parts, nx_parts, xm2_parts, xo2_parts, b2_parts = [], [], [], [], []
            if n_1pt > 0:
                rx_parts.append(rx_1pt[:n_1pt])
                nx_parts.append(nx_1pt[:n_1pt])
                xm2_parts.append(ones_1pt)
                xo2_parts.append(ones_1pt)
                b2_parts.append(b2_u[:n_1pt])
            if n_mp > 0:
                xm2_mp, xo2_mp = _stratified_mp_xy(n_mp, dev, gen)
                rx_parts.append(overwrite_mp_scalars_dense(rx_raw[:n_mp], xm2_mp, xo2_mp))
                nx_parts.append(overwrite_mp_scalars_dense(nx_raw[:n_mp], xm2_mp, xo2_mp))
                xm2_parts.append(xm2_mp)
                xo2_parts.append(xo2_mp)
                b2_parts.append(b2_u[:n_mp])
            rx_in = torch.cat(rx_parts, dim=0)
            nx_in = torch.cat(nx_parts, dim=0)
            x2_me = torch.cat(xm2_parts, dim=0)
            x2_opp = torch.cat(xo2_parts, dim=0)
            b2_all = torch.cat(b2_parts, dim=0)

            h2_s = trunk_s.forward_trunk(rx_in)
            lg2_s, vl2_s, vn2_s, ex2_s = t2_s(h2_s, nx_in)
            y2_s = t2_s.last_y
            t2_s.last_y = None

            if feat_anchor_weight > 0.0 and n_1pt > 0:
                loss_feat = loss_feat + 0.5 * (
                    F.mse_loss(h2_s[:n_1pt].float(), h2_t[:n_1pt].float())
                    + F.mse_loss(y2_s[:n_1pt].float(), y2_t[:n_1pt].float())
                )

            p2_node_t = _cat_paired(p2_node_t_u)
            lg2_t = _cat_paired(lg2_t_u)
            vl2_t = _cat_paired(vl2_t_u)
            ex2_t = _cat_paired(ex2_t_u)

            y2_node = match_equity_xy(x2_me, x2_opp, p2_node_t)
            loss_t2_node = _bce_excess(vn2_s, y2_node, row_w)

            rec_of, kid = ds_tr2.batch(b2_all)
            if len(kid) > 0:
                flat = ds_tr2.kflat[kid].long()
                kcell = ds_tr2.kcell[kid].long()
                p2_kid_t = torch.sigmoid(vl2_t[rec_of, flat].float())
                y2_kid = match_equity_xy(x2_me[rec_of], x2_opp[rec_of], p2_kid_t)
                kw = row_w[rec_of] if row_w is not None else None
                loss_t2_kid = _bce_excess(vl2_s[rec_of, flat], y2_kid, kw)
                loss_pol_kl = _policy_kl(lg2_s, lg2_t, rec_of, kcell, flat, batch)
            else:
                loss_t2_kid = torch.zeros((), device=dev)
                loss_pol_kl = torch.zeros((), device=dev)

            if cfg["lview"] and energy_mse_weight > 0.0:
                loss_energy = F.mse_loss(ex2_s[:, 1].float(), ex2_t[:, 1].float()) / e_var
            else:
                loss_energy = torch.zeros((), device=dev)

            loss = (
                2.5 * (loss_t1 + loss_t2_node + 2.5 * loss_t2_kid)
                + float(policy_kl_weight) * loss_pol_kl
                + float(energy_mse_weight) * loss_energy
                + float(feat_anchor_weight) * loss_feat
            )
            loss.backward()

            # Route MP slice gradients exclusively to opt_mp (exact mp_lr_mult * lr),
            # and keep sc[16] (`spawn_locked`, slice offset 0) strictly frozen so Phase B is untouched.
            if stem_w.grad is not None:
                mp_stem_p.grad = stem_w.grad[:, stem_lo:stem_hi].detach().clone()
                mp_stem_p.grad[:, 0].zero_()
                stem_w.grad[:, stem_lo:stem_hi].zero_()
            if t2_w.grad is not None:
                mp_t2_p.grad = t2_w.grad[:, t2_lo:t2_hi].detach().clone()
                mp_t2_p.grad[:, 0].zero_()
                t2_w.grad[:, t2_lo:t2_hi].zero_()

            torch.nn.utils.clip_grad_norm_(base_params, 5.0)
            torch.nn.utils.clip_grad_norm_([mp_stem_p, mp_t2_p], 5.0)

            with torch.no_grad():
                old_mp_stem = mp_stem_p.detach().clone()
                old_mp_t2 = mp_t2_p.detach().clone()

            opt_base.step()
            opt_mp.step()
            sched_base.step()
            sched_mp.step()

            # Exact (1, 1) DC-shift cancellation: since sc[17]=1/3 and sc[18]=1/3 at (1, 1),
            # compensate the fast MP step in PosNet's constant `ones(1)` channel (`stem_hi`) and
            # T2Net's `inp[1]` norm bias so 1-pt (1, 1) activations suffer ZERO step-size shock!
            with torch.no_grad():
                d_stem = mp_stem_p - old_mp_stem
                d_t2 = mp_t2_p - old_mp_t2
                stem_w[:, stem_lo:stem_hi].copy_(mp_stem_p)
                t2_w[:, t2_lo:t2_hi].copy_(mp_t2_p)
                if isinstance(net1_s, L.PosNet):
                    stem_w[:, stem_hi].sub_((d_stem[:, 1] + d_stem[:, 2]) / 3.0)
                t2_norm = t2_s.inp[1]
                dc_t2 = ((d_t2[:, 1] + d_t2[:, 2]) / 3.0).reshape(-1)
                if isinstance(t2_norm, nn.BatchNorm2d):
                    scale = t2_norm.weight / torch.sqrt(t2_norm.running_var + t2_norm.eps)
                    t2_norm.bias.sub_(scale * dc_t2)
                elif isinstance(t2_norm, SL.Affine2d):
                    scale = (t2_norm.gamma * t2_norm.scale).reshape(-1)
                    t2_norm.beta.sub_((scale * dc_t2).reshape(t2_norm.beta.shape))
                if step >= swa_start:
                    swa_count += 1
                    if swa_buf is None:
                        swa_buf = [p.detach().clone() for p in swa_params]
                    else:
                        inv = 1.0 / float(swa_count)
                        for sb, p in zip(swa_buf, swa_params):
                            sb.add_(p.detach() - sb, alpha=inv)

            last_stats = {
                "loss": float(loss.item()),
                "t1_kl": float(loss_t1.item()),
                "t2_node_kl": float(loss_t2_node.item()),
                "t2_kid_kl": float(loss_t2_kid.item()),
                "pol_kl": float(loss_pol_kl.item()),
                "e_mse": float(loss_energy.item()),
            }
            if (step + 1) % log_every == 0 or step == 0 or (step + 1) == steps:
                print(
                    f"step {step + 1:4d}/{steps} loss={last_stats['loss']:.5f} "
                    f"t1={last_stats['t1_kl']:.5f} t2_n={last_stats['t2_node_kl']:.5f} "
                    f"t2_k={last_stats['t2_kid_kl']:.5f} pol_kl={last_stats['pol_kl']:.5f} "
                    f"e_mse={last_stats['e_mse']:.5f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

        if swa_buf is not None:
            with torch.no_grad():
                for p, sb in zip(swa_params, swa_buf):
                    p.copy_(sb)
                stem_w[:, stem_lo].copy_(init_stem_sl)
                t2_w[:, t2_lo].copy_(init_t2_sl)

        # Stage output checkpoint atomically in a sibling temp dir
        stage_parent = os.path.dirname(dst_abs)
        os.makedirs(stage_parent, exist_ok=True)
        stage_dir = tempfile.mkdtemp(prefix=f".{os.path.basename(dst_abs)}.mpwarm_stage_", dir=stage_parent)
        shutil.copymode(src_abs, stage_dir)

        net1_cpu_sd = {k: v.detach().cpu().clone() for k, v in net1_s.state_dict().items()}
        t2_cpu_sd = {k: v.detach().cpu().clone() for k, v in t2_s.state_dict().items()}
        net1_cpu, trunk_cpu, t2_cpu = _build_models_22(cfg, net1_cpu_sd, t2_cpu_sd, torch.device("cpu"))
        net1_cpu.eval()
        trunk_cpu.eval()
        t2_cpu.eval()

        torch.save(net1_cpu.state_dict(), os.path.join(stage_dir, "net.pt"))
        torch.save(t2_cpu.state_dict(), os.path.join(stage_dir, "t2.pt"))

        # Copy auxiliary files (NEVER copy opt.pt!)
        for fn in AUX_FILES:
            sp = os.path.join(src_abs, fn)
            dp = os.path.join(stage_dir, fn)
            if os.path.exists(sp):
                shutil.copy2(sp, dp)

        # Export ONNX on CPU + lattice.json WITHOUT bootstrap_match_equity
        L.export_onnx(
            trunk_cpu,
            t2_cpu,
            stage_dir,
            torch.device("cpu"),
            value_prior_tau=cfg["value_prior_tau"],
            t1_from_t2=cfg["t1_from_t2"],
            t1_node=cfg["t1_node"],
            t1_trunk=cfg["t1_trunk"],
            lview_v2=cfg["lview_v2"],
            n_scalars=SL.N_SCALARS,
            lv_slots=cfg["lv_slots"],
        )
        lat_out_path = os.path.join(stage_dir, "lattice.json")
        lat_out = _load_json_if_exists(lat_out_path)
        for k, v in cfg["lattice_meta"].items():
            if k != "bootstrap_match_equity":
                lat_out.setdefault(k, v)
        lat_out.pop("bootstrap_match_equity", None)
        lat_out["sparse_planes"] = SL.SPARSE_PLANES
        lat_out["n_scalars"] = SL.N_SCALARS
        if cfg["lview"]:
            lat_out["lv_slots"] = cfg["lv_slots"]
        with open(lat_out_path, "w") as f:
            json.dump(lat_out, f)

        if os.path.exists(os.path.join(src_abs, "value_sparse.onnx")):
            SL.export_onnx(net1_cpu, stage_dir, torch.device("cpu"), n_scalars=SL.N_SCALARS)

        # Write meta.json WITHOUT bootstrap_match_equity
        meta_out = dict(cfg["meta"])
        meta_out.pop("bootstrap_match_equity", None)
        meta_out["sparse_planes"] = SL.SPARSE_PLANES
        meta_out["n_scalars"] = SL.N_SCALARS
        if cfg["lview"]:
            meta_out["lv_slots"] = cfg["lv_slots"]
        meta_out.setdefault("t1_arch", cfg["t1_arch"])
        meta_out.setdefault("arch", cfg["t2_arch"])
        meta_out.setdefault("lview", cfg["lview"])
        meta_out.setdefault("lview_v2", cfg["lview_v2"])
        meta_out.setdefault("norm", cfg["norm"])
        meta_out["mp_warmup"] = {
            "src": src_abs,
            "data": [os.path.abspath(d) for d in data_dirs],
            "steps": int(steps),
            "batch": int(batch),
            "lr": float(lr),
            "mp_lr_mult": float(mp_lr_mult),
            "anchor_1pt_frac": float(anchor_1pt_frac),
            "policy_kl_weight": float(policy_kl_weight),
            "energy_mse_weight": float(energy_mse_weight),
            "energy_var": float(e_var),
            "feat_anchor_weight": float(feat_anchor_weight),
            "seed": int(seed),
            "final_train": last_stats,
            "seconds": float(time.time() - t0),
        }
        with open(os.path.join(stage_dir, "meta.json"), "w") as f:
            json.dump(meta_out, f, indent=1)

        verify_report = None
        if verify:
            verify_report = verify_warmup(
                stage_dir,
                cfg,
                trunk_t,
                t2_t,
                trunk_s,
                t2_s,
                ds_ho1,
                ds_ho2,
                dev,
                bn_ref_stats=bn_ref_stats,
                onnx_tol=onnx_tol,
            )
            _print_verify_report(verify_report)
            meta_out["mp_warmup"]["verify"] = verify_report
            with open(os.path.join(stage_dir, "meta.json"), "w") as f:
                json.dump(meta_out, f, indent=1)

        # Commit stage_dir -> dst_abs
        if os.path.isdir(dst_abs):
            os.rmdir(dst_abs)
        os.rename(stage_dir, dst_abs)
        stage_dir = None

        return {
            "src": src_abs,
            "dst": dst_abs,
            "n_scalars": SL.N_SCALARS,
            "final_train": last_stats,
            "verify": verify_report,
        }
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved_globals
        if stage_dir is not None and os.path.isdir(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)


def main(argv=None):
    default_device = "cpu" if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else "auto"
    ap = argparse.ArgumentParser(
        description="Lossless multi-point equity distillation / warm-up for 22-scalar Minions checkpoints."
    )
    ap.add_argument("--src", required=True, help="Input 22-scalar checkpoint directory (never mutated)")
    ap.add_argument("--dst", required=True, help="Output checkpoint directory (out-of-place)")
    ap.add_argument("--data", nargs="+", required=True, help="1+ data dirs containing t1/ and t2/ chunks")
    ap.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=default_device,
        help="Device (default: cpu when CUDA_VISIBLE_DEVICES='', else auto)",
    )
    ap.add_argument("--steps", type=int, default=300, help="Warm-up optimization steps (default: 300)")
    ap.add_argument("--batch", type=int, default=256, help="Minibatch size for T1 and T2 (default: 256)")
    ap.add_argument("--lr", type=float, default=3e-4, help="Base learning rate (default: 3e-4)")
    ap.add_argument(
        "--mp-lr-mult",
        type=float,
        default=10.0,
        help="LR multiplier for the 6 MP scalar input slices in stem.0 and inp.0 (default: 10.0)",
    )
    ap.add_argument(
        "--anchor-1pt-frac",
        type=float,
        default=0.33,
        help="Fraction of each batch anchored at (1, 1) (default: 0.33)",
    )
    ap.add_argument("--policy-kl-weight", type=float, default=1.0, help="T2 policy KL anchor weight (default: 1.0)")
    ap.add_argument("--energy-mse-weight", type=float, default=0.5, help="T2 energy MSE anchor weight (default: 0.5)")
    ap.add_argument(
        "--feat-anchor-weight",
        type=float,
        default=0.5,
        help="1-pt (1,1) trunk/T2 feature MSE anchor weight (default: 0.5)",
    )
    ap.add_argument("--max-t1", type=int, default=12000, help="Max T1 training records (default: 12000)")
    ap.add_argument("--max-t2", type=int, default=12000, help="Max T2 training records (default: 12000)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    ap.add_argument("--wd", type=float, default=0.0, help="Weight decay for base params (default: 0.0)")
    ap.add_argument("--onnx-tol", type=float, default=1e-5, help="Max abs diff tolerance for ONNX parity (default: 1e-5)")
    ap.add_argument("--verify", action="store_true", help="Run post-warmup held-out + ONNX CPU parity verification")
    args = ap.parse_args(argv)

    res = warmup_checkpoint(
        src_dir=args.src,
        dst_dir=args.dst,
        data_dirs=args.data,
        device=args.device,
        steps=args.steps,
        batch=args.batch,
        lr=args.lr,
        mp_lr_mult=args.mp_lr_mult,
        anchor_1pt_frac=args.anchor_1pt_frac,
        policy_kl_weight=args.policy_kl_weight,
        energy_mse_weight=args.energy_mse_weight,
        feat_anchor_weight=args.feat_anchor_weight,
        max_t1=args.max_t1,
        max_t2=args.max_t2,
        seed=args.seed,
        wd=args.wd,
        verify=args.verify,
        onnx_tol=args.onnx_tol,
    )
    print(f"warmup_mp_equity: saved {res['dst']}", flush=True)


if __name__ == "__main__":
    main()
