#!/usr/bin/env python3
"""Lossless warm-start surgery widening `arb24` checkpoints from `D_UNIT = 13` to `D_UNIT = 15`
(adding `stat[13] = flurry` and `stat[14] = blink` while keeping `D_UNIT_PAD = 16` unchanged).

Strictly CPU-only (forces `CUDA_VISIBLE_DEVICES=""` before importing torch/onnxruntime).
NEVER modifies `--src` in place; fails if `--dst` exists unless `--overwrite` is given.

Widens the exact 5 parameter tensors (and corresponding AdamW moments in `opt.pt` when present):
  1. `t0.in_proj.weight`:              `[64, 15] -> [64, 17]` (shifts `can_buy_me/opp` 13..15 -> 15..17)
  2. `net1.stem.0.weight`:             `[ch, 118+H, 3, 3] -> [ch, 126+H, 3, 3]` (4x `D_UNIT` slices)
  3. `t2.inp.0.weight`:                `[ch, C+91, 1, 1] -> [ch, C+101, 1, 1]` (5x `D_UNIT` slices)
  4. `t2.spawn_gather.stat_q.weight`:  `[26, ch, 1, 1] -> [30, ch, 1, 1]` (2x `D_UNIT` slices)
  5. `t2.spawn_gather.stat_b.weight`:  `[2, 13] -> [2, 15]` (1x `D_UNIT` slice)

Usage:
  python3 python/upgrade_arb24_to_kw.py \
      --src data/models/minions/board10/nets/gen569 \
      --dst /tmp/gen569_kw15 \
      --verify
"""

import argparse
import copy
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
import onnx
import onnxruntime as ort
import torch


def _infer_board_n_from_dir(src_dir):
    t2_path = os.path.join(src_dir, "t2.pt")
    if os.path.exists(t2_path):
        sd = torch.load(t2_path, map_location="cpu", weights_only=False)
        w = sd.get("vfc.0.weight")
        if w is not None and w.ndim == 2 and w.shape[1] % 4 == 0:
            cells = w.shape[1] // 4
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

FORBIDDEN_TRT10_OPS = ("GatherElements", "ScatterElements", "Range", "OneHot")

OLD_D_UNIT = L.D_UNIT_LEGACY  # 13
NEW_D_UNIT = L.D_UNIT         # 15


def build_widen_specs(old_d, new_d, c_trunk, hex_planes):
    """Programmatically derive the exact slice-copy plans for all 5 widened parameter tensors
    from `minions_lattice_learner.py`'s encoder layout constants.

    Returns a dict keyed by canonical optimizer parameter name:
      `name -> (dim, old_size, new_size, copy_ranges)`
    where `copy_ranges` is a list of `(old_start, new_start, length)` tuples.
    Every old index `0..old_size-1` is verified to map exactly once and every unmapped new index
    corresponds strictly to a newly inserted `[old_d..new_d]` (`flurry`, `blink`) slot.
    """
    old_d = int(old_d)
    new_d = int(new_d)
    c = int(c_trunk)
    h_p = L.HEX_PLANES_COUNT if hex_planes else 0
    assert 0 < old_d < new_d <= L.D_UNIT_PAD, (old_d, new_d, L.D_UNIT_PAD)

    # 1. RosterT0Net.in_proj.weight: [dim, d + 2]
    #    Layout: [stat_vec(d), can_buy_me(1), can_buy_opp(1)]
    t0_ranges = [
        (0, 0, old_d),
        (old_d, new_d, 2),
    ]
    t0_spec = (1, old_d + 2, new_d + 2, t0_ranges)

    # 2. PosNetArb.stem.0.weight: [ch, 4*d + 2 + ARB_POS_SCALARS + 1 + H + T0_CTX_DIM + ARB_REINF_ORD_DIM, 3, 3]
    #    Layout (PosNetArb.inputs_with_base):
    #      my_board(d), opp_board(d), terr(2), sc_pos(ARB_POS_SCALARS=15),
    #      my_reinf_stat(d), opp_reinf_stat(d), ones(1), hex(H), ctx(T0_CTX_DIM + ARB_REINF_ORD_DIM = 48)
    terr_sc = 2 + L.ARB_POS_SCALARS_S18
    tail_t1 = 1 + h_p + L.T0_CTX_DIM + L.ARB_REINF_ORD_DIM
    t1_ranges = [
        (0, 0, old_d),                                                    # my_board
        (old_d, new_d, old_d),                                            # opp_board
        (2 * old_d, 2 * new_d, terr_sc),                                  # terr + sc_pos
        (2 * old_d + terr_sc, 2 * new_d + terr_sc, old_d),                # my_reinf_stat
        (3 * old_d + terr_sc, 3 * new_d + terr_sc, old_d),                # opp_reinf_stat
        (4 * old_d + terr_sc, 4 * new_d + terr_sc, tail_t1),              # ones + hex + ctx
    ]
    t1_spec = (1, 4 * old_d + terr_sc + tail_t1, 4 * new_d + terr_sc + tail_t1, t1_ranges)

    # 3. T2NetArb.inp.0.weight: [ch, c + 5*d + 8 + N_GLOBAL_SCALARS, 1, 1]
    #    Layout (T2NetArb.forward_features_from_planes / _arb_expand_t2_planes):
    #      h(c), my_board(d), opp_board(d), terr(2)+fl0(4)=6, final_stats(d),
    #      fl1(2)+nscal(N_GLOBAL_SCALARS=18)=20, my_reinf_stat(d), opp_reinf_stat(d)
    terr_fl0 = 2 + 4
    fl1_scal = 2 + L.N_GLOBAL_SCALARS_S18
    t2_inp_ranges = [
        (0, 0, c),                                                                              # h
        (c, c, old_d),                                                                          # my_board
        (c + old_d, c + new_d, old_d),                                                          # opp_board
        (c + 2 * old_d, c + 2 * new_d, terr_fl0),                                               # terr + fl0
        (c + 2 * old_d + terr_fl0, c + 2 * new_d + terr_fl0, old_d),                            # final_stats
        (c + 3 * old_d + terr_fl0, c + 3 * new_d + terr_fl0, fl1_scal),                         # fl1 + nscal
        (c + 3 * old_d + terr_fl0 + fl1_scal, c + 3 * new_d + terr_fl0 + fl1_scal, old_d),      # my_reinf_stat
        (c + 4 * old_d + terr_fl0 + fl1_scal, c + 4 * new_d + terr_fl0 + fl1_scal, old_d),      # opp_reinf_stat
    ]
    t2_inp_spec = (
        1,
        c + 5 * old_d + terr_fl0 + fl1_scal,
        c + 5 * new_d + terr_fl0 + fl1_scal,
        t2_inp_ranges,
    )

    # 4. T2NetArb.spawn_gather.stat_q.weight: [2*d, ch, 1, 1] (dim 0: pol_stat(d), val_stat(d))
    stat_q_ranges = [
        (0, 0, old_d),
        (old_d, new_d, old_d),
    ]
    stat_q_spec = (0, 2 * old_d, 2 * new_d, stat_q_ranges)

    # 5. T2NetArb.spawn_gather.stat_b.weight: [2, d] (dim 1: stat(d))
    stat_b_ranges = [
        (0, 0, old_d),
    ]
    stat_b_spec = (1, old_d, new_d, stat_b_ranges)

    specs = {
        "t0.in_proj.weight": t0_spec,
        "net1.stem.0.weight": t1_spec,
        "t2.inp.0.weight": t2_inp_spec,
        "t2.spawn_gather.stat_q.weight": stat_q_spec,
        "t2.spawn_gather.stat_b.weight": stat_b_spec,
    }
    # Self-verify bijection on old indices and disjointness on new indices
    for name, (_dim, old_sz, new_sz, ranges) in specs.items():
        old_seen = np.zeros(old_sz, dtype=bool)
        new_seen = np.zeros(new_sz, dtype=bool)
        for os_, ns_, ln in ranges:
            assert ln >= 0 and os_ >= 0 and ns_ >= 0, (name, os_, ns_, ln)
            assert os_ + ln <= old_sz and ns_ + ln <= new_sz, (name, os_, ns_, ln, old_sz, new_sz)
            assert not old_seen[os_ : os_ + ln].any(), f"overlapping old slice in {name}"
            assert not new_seen[ns_ : ns_ + ln].any(), f"overlapping new slice in {name}"
            old_seen[os_ : os_ + ln] = True
            new_seen[ns_ : ns_ + ln] = True
        assert bool(old_seen.all()), f"unmapped old index in {name}"
        delta = new_d - old_d
        assert int((~new_seen).sum()) % delta == 0, f"unexpected zero-slice count in {name}"
    return specs


def widen_tensor(t, dim, old_size, new_size, copy_ranges):
    """Widen `t` along axis `dim` from `old_size` -> `new_size`, copying `copy_ranges` verbatim
    and zero-initializing all newly inserted slices."""
    if t.shape[dim] != old_size:
        raise ValueError(f"expected shape[{dim}] == {old_size}, got tensor shape {tuple(t.shape)}")
    new_shape = list(t.shape)
    new_shape[dim] = new_size
    out = torch.zeros(new_shape, dtype=t.dtype, device=t.device)
    for os_, ns_, ln in copy_ranges:
        if ln == 0:
            continue
        src_sl = [slice(None)] * t.ndim
        dst_sl = [slice(None)] * t.ndim
        src_sl[dim] = slice(os_, os_ + ln)
        dst_sl[dim] = slice(ns_, ns_ + ln)
        out[tuple(dst_sl)] = t[tuple(src_sl)]
    return out


def _load_src_arb24(src_dir):
    """Load an existing `d_unit=13` `arb24` checkpoint on CPU without mutating global SL flags."""
    meta_path = os.path.join(src_dir, "meta.json")
    lat_path = os.path.join(src_dir, "lattice.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    else:
        meta = {}
    if os.path.exists(lat_path):
        with open(lat_path) as f:
            lat = json.load(f)
    else:
        lat = {}
    if not (meta.get("arb_roster") or lat.get("arb_roster")):
        raise ValueError(f"{src_dir} is not an arb24 checkpoint (arb_roster not true in meta.json/lattice.json)")

    t0_pt = os.path.join(src_dir, "t0.pt")
    n1_pt = os.path.join(src_dir, "net.pt")
    t2_pt = os.path.join(src_dir, "t2.pt")
    for p in (t0_pt, n1_pt, t2_pt):
        if not os.path.exists(p):
            raise FileNotFoundError(f"missing required checkpoint file: {p}")

    t0_sd = torch.load(t0_pt, map_location="cpu", weights_only=False)
    n1_sd = torch.load(n1_pt, map_location="cpu", weights_only=False)
    t2_sd = torch.load(t2_pt, map_location="cpu", weights_only=False)

    inferred_d = int(t0_sd["in_proj.weight"].shape[1]) - 2
    if inferred_d != OLD_D_UNIT:
        raise ValueError(
            f"expected source checkpoint with d_unit={OLD_D_UNIT}, got d_unit={inferred_d} "
            f"(t0.in_proj.weight shape={tuple(t0_sd['in_proj.weight'].shape)})"
        )
    meta_d = lat.get("d_unit", meta.get("d_unit"))
    if meta_d is not None and int(meta_d) != OLD_D_UNIT:
        raise ValueError(f"source meta/lattice d_unit={meta_d} disagrees with t0 weights ({inferred_d})")

    norm = meta.get("norm", "bn" if any(k.endswith("running_mean") for k in t2_sd) else "affine")
    gpool = bool(meta.get("gpool", any(".gp." in k or ".gpool." in k for k in t2_sd)))
    gpool_se = bool(meta.get("gpool_se", any(".se." in k or ".gpool_se." in k for k in t2_sd)))

    t1_arch = meta.get("t1_arch")
    if not t1_arch:
        c1 = int(n1_sd["stem.0.weight"].shape[0])
        b1 = max(int(k.split(".")[1]) for k in n1_sd if k.startswith("blocks.")) + 1
        t1_arch = f"pos:{c1}x{b1}"
    t2_arch = meta.get("arch")
    if not t2_arch:
        c2 = int(t2_sd["inp.0.weight"].shape[0])
        b2 = max(int(k.split(".")[1]) for k in t2_sd if k.startswith("blocks.")) + 1
        t2_arch = f"{c2}x{b2}"

    hex_planes = bool(meta.get("hex_planes", False))
    t1_rich_head = bool(meta.get("t1_rich_head", any(k.startswith("head.head.") for k in n1_sd)))
    pos_tf = int(meta.get("pos_tf", 0))
    energy_arch = meta.get("energy_arch") or (
        "conv3x3_pool" if any(k.startswith("ehead.head.") for k in t2_sd) else "orig"
    )
    vhead_res = bool(meta.get("vhead_res", any(k.startswith("vhead_res.") for k in t2_sd)))
    kid_move_gather = bool(meta.get("kid_move_gather", any(k.startswith("move_gather.") for k in t2_sd)))
    kid_adv = bool(meta.get("kid_adv", False))
    t1_node = bool(meta.get("t1_node", False))
    t1_trunk = bool(meta.get("t1_trunk", False))

    cfg = {
        "t1_arch": t1_arch,
        "arch": t2_arch,
        "norm": norm,
        "gpool": gpool,
        "gpool_se": gpool_se,
        "hex_planes": hex_planes,
        "t1_rich_head": t1_rich_head,
        "pos_tf": pos_tf,
        "energy_arch": energy_arch,
        "vhead_res": vhead_res,
        "kid_move_gather": kid_move_gather,
        "kid_adv": kid_adv,
        "t1_node": t1_node,
        "t1_trunk": t1_trunk,
        "value_prior_tau": float(lat.get("value_prior_tau", meta.get("value_prior_tau", 0.0))),
        "prior_temp": lat.get("prior_temp", meta.get("prior_temp", None)),
    }

    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = norm, gpool, gpool_se
        t0_old = L.RosterT0Net(d_unit=OLD_D_UNIT)
        t0_old.load_state_dict(t0_sd, strict=True)
        t0_old.eval()

        net1_old = L.build_t1_arb(
            t1_arch, hex_planes=hex_planes, rich_head=t1_rich_head, pos_tf=pos_tf, d_unit=OLD_D_UNIT,
            n_global_scalars=L.N_GLOBAL_SCALARS_S18, per_side_necro=False,
        )
        net1_old.load_state_dict(n1_sd, strict=True)
        net1_old.eval()
        trunk_old = L.TrunkArb(net1_old, update_unused_head_bn=not t1_trunk).eval()

        c_trunk = int(net1_old.stem[0].out_channels)
        ch, blocks, heads = L.parse_arch(t2_arch)
        t2_old = L.T2NetArb(
            c_trunk,
            ch,
            blocks,
            lview=True,
            heads=heads,
            energy_arch=energy_arch,
            vhead_res=vhead_res,
            kid_move_gather=kid_move_gather,
            kid_adv=kid_adv,
            d_unit=OLD_D_UNIT,
            n_global_scalars=L.N_GLOBAL_SCALARS_S18,
            per_side_necro=False,
        )
        t2_old.load_state_dict(t2_sd, strict=True)
        t2_old.eval()
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    return t0_old, net1_old, trunk_old, t2_old, meta, lat, cfg


def _copy_and_widen_sd(old_sd, new_sd, prefix, specs):
    """Strictly copy all state_dict tensors from `old_sd` -> `new_sd`, widening only keys listed
    in `specs` (under `f"{prefix}.{k}"`) and failing loudly on ANY unexpected key or shape mismatch."""
    old_keys = set(old_sd.keys())
    new_keys = set(new_sd.keys())
    if old_keys != new_keys:
        raise ValueError(
            f"{prefix} state_dict key mismatch: extra_old={sorted(old_keys - new_keys)}, "
            f"extra_new={sorted(new_keys - old_keys)}"
        )
    out = {}
    widened = []
    for k, v_old in old_sd.items():
        full_name = f"{prefix}.{k}"
        v_exp = new_sd[k]
        if full_name in specs:
            dim, old_sz, new_sz, ranges = specs[full_name]
            v_w = widen_tensor(v_old, dim, old_sz, new_sz, ranges)
            if tuple(v_w.shape) != tuple(v_exp.shape):
                raise ValueError(
                    f"widened shape mismatch for {full_name}: got {tuple(v_w.shape)}, expected {tuple(v_exp.shape)}"
                )
            out[k] = v_w
            widened.append((full_name, tuple(v_old.shape), tuple(v_w.shape)))
        else:
            if tuple(v_old.shape) != tuple(v_exp.shape):
                raise ValueError(
                    f"unexpected shape mismatch on non-widened tensor {full_name}: "
                    f"old={tuple(v_old.shape)} vs new={tuple(v_exp.shape)}"
                )
            out[k] = v_old.clone()
    return out, widened


def upgrade_models(t0_old, net1_old, t2_old, cfg):
    """Losslessly widen `(RosterT0Net, PosNetArb, T2NetArb)` from `d_unit=13` -> `d_unit=15`."""
    c_trunk = int(net1_old.stem[0].out_channels)
    specs = build_widen_specs(OLD_D_UNIT, NEW_D_UNIT, c_trunk=c_trunk, hex_planes=cfg["hex_planes"])

    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = cfg["norm"], cfg["gpool"], cfg["gpool_se"]
        t0_new = L.RosterT0Net(d_unit=NEW_D_UNIT)
        net1_new = L.build_t1_arb(
            cfg["t1_arch"],
            hex_planes=cfg["hex_planes"],
            rich_head=cfg["t1_rich_head"],
            pos_tf=cfg["pos_tf"],
            d_unit=NEW_D_UNIT,
            n_global_scalars=L.N_GLOBAL_SCALARS_S18,
            per_side_necro=False,
        )
        ch, blocks, heads = L.parse_arch(cfg["arch"])
        t2_new = L.T2NetArb(
            c_trunk,
            ch,
            blocks,
            lview=True,
            heads=heads,
            energy_arch=cfg["energy_arch"],
            vhead_res=cfg["vhead_res"],
            kid_move_gather=cfg["kid_move_gather"],
            kid_adv=cfg["kid_adv"],
            d_unit=NEW_D_UNIT,
            n_global_scalars=L.N_GLOBAL_SCALARS_S18,
            per_side_necro=False,
        )
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    sd0_new, w0 = _copy_and_widen_sd(t0_old.state_dict(), t0_new.state_dict(), "t0", specs)
    sd1_new, w1 = _copy_and_widen_sd(net1_old.state_dict(), net1_new.state_dict(), "net1", specs)
    sd2_new, w2 = _copy_and_widen_sd(t2_old.state_dict(), t2_new.state_dict(), "t2", specs)

    widened_all = w0 + w1 + w2
    if {n for n, _, _ in widened_all} != set(specs.keys()):
        raise RuntimeError(
            f"expected exactly 5 widened tensors {sorted(specs.keys())}, got {sorted(n for n, _, _ in widened_all)}"
        )

    t0_new.load_state_dict(sd0_new, strict=True)
    net1_new.load_state_dict(sd1_new, strict=True)
    t2_new.load_state_dict(sd2_new, strict=True)
    t0_new.eval()
    net1_new.eval()
    t2_new.eval()
    return t0_new, net1_new, t2_new, specs, widened_all


def widen_opt_payload(payload, t0_new, net1_new, t2_new, specs):
    """Widen `opt.pt` AdamW moments (`exp_avg`, `exp_avg_sq`, `max_exp_avg_sq`) on the exact 5 widened
    tensors using the same index mapping, preserving `step`, `param_groups`, and all other state."""
    if not isinstance(payload, dict) or "compat" not in payload or "state_dict" not in payload:
        raise ValueError("opt.pt missing required 'compat' or 'state_dict' keys")
    compat = payload["compat"]
    sd = payload["state_dict"]
    param_names = compat.get("param_names")
    group_shapes = compat.get("group_shapes")
    param_groups = sd.get("param_groups")
    state = sd.get("state")
    if not (
        isinstance(param_names, list)
        and isinstance(group_shapes, list)
        and isinstance(param_groups, list)
        and isinstance(state, dict)
        and len(param_names) == len(group_shapes) == len(param_groups)
    ):
        raise ValueError("malformed opt.pt compat/state_dict structure")

    expected_new_shapes = {}
    for prefix, mod in (("t0", t0_new), ("net1", net1_new), ("t2", t2_new)):
        for n, p in mod.named_parameters():
            expected_new_shapes[f"{prefix}.{n}"] = list(p.shape)

    new_compat = copy.deepcopy(compat)
    new_group_shapes = [list(g) for g in group_shapes]
    new_state = {}
    widened_opt = []

    pid_to_name = {}
    for gi, (names, shapes, pg) in enumerate(zip(param_names, group_shapes, param_groups)):
        pids = pg.get("params", ())
        if not (len(names) == len(shapes) == len(pids)):
            raise ValueError(f"opt.pt group {gi} length mismatch: names={len(names)}, shapes={len(shapes)}, pids={len(pids)}")
        for pi, (name, sh, pid) in enumerate(zip(names, shapes, pids)):
            pid_to_name[pid] = (name, sh)
            if name not in expected_new_shapes:
                raise ValueError(f"opt.pt contains unknown parameter {name!r}")
            exp_sh = expected_new_shapes[name]
            if name in specs:
                dim, old_sz, new_sz, _ranges = specs[name]
                if sh[dim] != old_sz or exp_sh[dim] != new_sz:
                    raise ValueError(
                        f"opt.pt shape mismatch on widened param {name}: saved={sh}, expected_new={exp_sh}"
                    )
                check_sh = list(sh)
                check_sh[dim] = new_sz
                if check_sh != exp_sh:
                    raise ValueError(f"opt.pt non-widened dims mismatch on {name}: {sh} vs {exp_sh}")
                new_group_shapes[gi][pi] = list(exp_sh)
                widened_opt.append((name, tuple(sh), tuple(exp_sh), pid))
            else:
                if list(sh) != exp_sh:
                    raise ValueError(f"opt.pt unexpected shape mismatch on non-widened param {name}: {sh} vs {exp_sh}")

    if not compat.get("freeze_trunk", False) and not compat.get("energy_only", False):
        found_names = {n for n, _, _, _ in widened_opt}
        if found_names != set(specs.keys()):
            raise ValueError(
                f"opt.pt missing expected widened params: expected={sorted(specs.keys())}, found={sorted(found_names)}"
            )

    for pid, st in state.items():
        if pid not in pid_to_name:
            raise ValueError(f"opt.pt contains orphan state pid {pid}")
        name, old_sh = pid_to_name[pid]
        st_new = {}
        for sk, sv in st.items():
            if name in specs and sk in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                dim, old_sz, new_sz, ranges = specs[name]
                if list(sv.shape) != list(old_sh):
                    raise ValueError(f"opt.pt state[{pid}]({name}).{sk} shape {tuple(sv.shape)} != {old_sh}")
                st_new[sk] = widen_tensor(sv, dim, old_sz, new_sz, ranges)
            else:
                st_new[sk] = sv.clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv)
        new_state[pid] = st_new

    new_compat["group_shapes"] = new_group_shapes
    bn_crc_new = L._bn_stats_crc(net1_new, t2_new, t0_new)
    if "bn_stats_crc" in compat and int(compat["bn_stats_crc"]) != int(bn_crc_new):
        raise ValueError(
            f"BN stats CRC mismatch after lossless surgery: saved={compat['bn_stats_crc']} vs new={bn_crc_new}"
        )
    new_compat["bn_stats_crc"] = int(bn_crc_new)

    new_sd = {
        "state": new_state,
        "param_groups": copy.deepcopy(param_groups),
    }
    return {"compat": new_compat, "state_dict": new_sd}, widened_opt


def _make_legacy_15unit_mlrs_entry(rng):
    """Build a random 24-slot permutation of a 15-unit legacy (`flags2=0`, `flurry=0`, `blink=0`) roster."""
    entry = np.zeros(1, dtype=L.MLRS_DTYPE)[0]
    chosen = rng.choice(L.MAX_ROSTER_SLOTS, size=15, replace=False)
    av0 = 1 << 1  # Zombie always buyable
    av1 = 1 << 1
    for idx, s in enumerate(chosen):
        is_uns = bool(idx == 0 or rng.random() < 0.15)
        atk = 0 if is_uns else int(rng.integers(1, 10))
        dfn = int(rng.integers(1, 10))
        spd = int(rng.integers(1, 4))
        rn = int(rng.integers(1, 4))
        cost = int(rng.integers(2, 9))
        reb = int(rng.integers(0, cost))
        fl = L.UNIT_FLAG_OCCUPIED
        if is_uns:
            fl |= L.UNIT_FLAG_UNSUMMON
        if rng.random() < 0.25:
            fl |= L.UNIT_FLAG_LUMBERING
        if rng.random() < 0.35:
            fl |= L.UNIT_FLAG_FLYING
        if rng.random() < 0.35:
            fl |= L.UNIT_FLAG_PERSISTENT
        if rng.random() < 0.25:
            fl |= L.UNIT_FLAG_SPAWN
        # Strictly legacy: flags2 = 0 (flurry = 0, blink = 0)
        entry["slots"][int(s)] = (atk, dfn, spd, rn, cost, reb, fl, 0)
        if idx < 4 or rng.random() < 0.7:
            av0 |= 1 << (2 + int(s))
        if idx >= 11 or rng.random() < 0.7:
            av1 |= 1 << (2 + int(s))
    entry["avail"][0] = av0
    entry["avail"][1] = av1
    return entry


def _build_legacy_parity_batch(rng, batch=8):
    """Build matched `d_unit=13` and `d_unit=15` inputs for random 24-slot permutations of
    15-unit legacy rosters (`flurry=0, blink=0`), covering all 67 kid slot families."""
    B = int(batch)
    rs13 = np.zeros((B, L.MAX_ROSTER_SLOTS, OLD_D_UNIT + 2), dtype=np.float32)
    rs15 = np.zeros((B, L.MAX_ROSTER_SLOTS, NEW_D_UNIT + 2), dtype=np.float32)
    for b in range(B):
        e = _make_legacy_15unit_mlrs_entry(rng)
        side = b & 1
        rs13[b] = L.mlrs_entry_to_roster_static(e, side, d_unit=OLD_D_UNIT)
        rs15[b] = L.mlrs_entry_to_roster_static(e, side, d_unit=NEW_D_UNIT)
        np.testing.assert_array_equal(rs15[b, :, :OLD_D_UNIT], rs13[b, :, :OLD_D_UNIT])
        np.testing.assert_array_equal(rs15[b, :, OLD_D_UNIT:NEW_D_UNIT], 0.0)
        np.testing.assert_array_equal(rs15[b, :, NEW_D_UNIT:], rs13[b, :, OLD_D_UNIT:])

    rtbl13 = rs13[:, :, :OLD_D_UNIT].copy()
    rtbl15 = rs15[:, :, :NEW_D_UNIT].copy()

    rboard = np.zeros((B, SL.CELLS), dtype=np.int32)
    nfinal = np.zeros((B, SL.CELLS), dtype=np.int32)
    nflags = np.zeros((B, SL.CELLS), dtype=np.int32)
    for b in range(B):
        occ_slots = np.flatnonzero(rs13[b, :, 0] > 0.5)
        rboard[b, 0] = 1
        rboard[b, SL.CELLS - 1] = 27
        occ_c = rng.choice(np.arange(1, SL.CELLS - 1), size=14, replace=False)
        for ci in occ_c:
            side = int(rng.integers(0, 2))
            u = 1 if rng.random() < 0.2 else (2 + int(rng.choice(occ_slots)))
            rboard[b, ci] = (1 + u) if side == 0 else (27 + u)
        fin_c = rng.choice(SL.CELLS, size=10, replace=False)
        for ci in fin_c:
            u = int(rng.choice([0, 1] + [2 + int(s) for s in occ_slots]))
            nfinal[b, ci] = 1 + u
        fl_c = rng.choice(SL.CELLS, size=14, replace=False)
        nflags[b, fl_c] = rng.integers(1, 64, size=len(fl_c), dtype=np.int32)

    rterr = rng.choice([0, 0, 0, 1, 2, 3], size=(B, SL.CELLS)).astype(np.int32)
    rreinf = np.zeros((B, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    nreinf = np.zeros((B, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    for b in range(B):
        occ_slots = np.flatnonzero(rs13[b, :, 0] > 0.5)
        for side in (0, 1):
            s1 = rng.choice(occ_slots, size=3, replace=False)
            rreinf[b, s1, side] = rng.integers(1, 3, size=3).astype(np.float32)
            s2 = rng.choice(occ_slots, size=3, replace=False)
            nreinf[b, s2, side] = rng.integers(1, 3, size=3).astype(np.float32)

    rscal = rng.uniform(0.0, 0.8, size=(B, L.N_GLOBAL_SCALARS_S18)).astype(np.float32)
    rscal[:, 9:12] = 0.0
    nscal = rng.uniform(0.0, 0.8, size=(B, L.N_GLOBAL_SCALARS_S18)).astype(np.float32)

    kid_list = []
    probe_cells = (0, SL.N - 1, SL.CELLS // 2, SL.CELLS - 1)
    for row in range(B):
        for ci, cell in enumerate(probe_cells):
            if (row + ci) % 2 == 0:
                for slot in range(L.LV_SLOTS_ARB):
                    kid_list.append(row * SL.CELLS * L.LV_SLOTS_ARB + cell * L.LV_SLOTS_ARB + slot)
    kid_rand = rng.integers(0, B * SL.CELLS * L.LV_SLOTS_ARB, size=(B * 24,), dtype=np.int32)
    kid = np.concatenate([np.array(kid_list, dtype=np.int32), kid_rand])
    return {
        "rs13": rs13,
        "rs15": rs15,
        "rtbl13": rtbl13,
        "rtbl15": rtbl15,
        "rboard": rboard,
        "rterr": rterr,
        "rreinf": rreinf,
        "rscal": rscal,
        "nfinal": nfinal,
        "nflags": nflags,
        "nreinf": nreinf,
        "nscal": nscal,
        "kid": kid,
    }


def _export_folded_fp32_onnx(t0_net, trunk, t2, out_dir, cfg):
    """Export pure-FP32 (`fp16_out=False`) folded graphs for exact ORT FP32 parity verification."""
    t0_net.eval()
    trunk.eval()
    t2.eval()
    d_unit = int(t0_net.d_unit)
    f_w = L.fold_t2_arb_weights(t2)
    b = 2
    rs = torch.zeros(b, L.MAX_ROSTER_SLOTS, d_unit + 2, dtype=torch.float32)
    torch.onnx.export(
        L.T0ExportFolded(t0_net, t2, folded=f_w, fp16_out=False).eval(),
        (rs,),
        os.path.join(out_dir, "t0.onnx"),
        input_names=["roster_static"],
        output_names=["t0_ctx", "t0_slot", "r_final48", "r_reinf48", "r_tbl16", "r_slot_fc", "r_stat_b"],
        dynamic_axes={
            "roster_static": {0: "b"}, "t0_ctx": {0: "b"}, "t0_slot": {0: "b"},
            "r_final48": {0: "b"}, "r_reinf48": {0: "b"}, "r_tbl16": {0: "b"},
            "r_slot_fc": {0: "b"}, "r_stat_b": {0: "b"},
        },
        opset_version=17,
        dynamo=False,
    )
    t1_mod = L.Tier1ExportArbFolded(
        trunk, t2, use_t2_value=not cfg["t1_trunk"], pos_value=not cfg["t1_node"], folded=f_w, fp16_out=False
    ).eval()
    t1_in = (
        torch.zeros(b, SL.CELLS, dtype=torch.int32),
        torch.zeros(b, SL.CELLS, dtype=torch.int32),
        torch.zeros(b, L.N_GLOBAL_SCALARS_S18, dtype=torch.float32),
        torch.zeros(b, L.MAX_ROSTER_SLOTS, 2, dtype=torch.float32),
        torch.zeros(b, L.MAX_ROSTER_SLOTS, d_unit, dtype=torch.float32),
        torch.zeros(b, L.T0_CTX_DIM, dtype=torch.float32),
    )
    torch.onnx.export(
        t1_mod,
        t1_in,
        os.path.join(out_dir, "tier1.onnx"),
        input_names=["rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx"],
        output_names=["v1", "h"],
        dynamic_axes={
            "rboard": {0: "b"}, "rterr": {0: "b"}, "rscal": {0: "b"},
            "rreinf": {0: "b"}, "rtbl": {0: "b"}, "rt0_ctx": {0: "b"},
            "v1": {0: "b"}, "h": {0: "b"},
        },
        opset_version=17,
        dynamo=False,
    )
    ch = int(t2.ch)
    u, k_tot = 4, 8
    torch.onnx.export(
        L.Tier2ExportArbFolded(t2, folded=f_w).eval(),
        (
            torch.zeros(u, ch, SL.N, SL.N, dtype=torch.float32),
            torch.zeros(u, 27, ch, dtype=torch.float32),
            torch.zeros(u, L.MAX_ROSTER_SLOTS * 2, ch, dtype=torch.float32),
            torch.zeros(u, L.MAX_ROSTER_SLOTS, L.D_UNIT_PAD, dtype=torch.float32),
            torch.zeros(u, L.MAX_ROSTER_SLOTS, 32, dtype=torch.float32),
            torch.zeros(u, L.MAX_ROSTER_SLOTS, 2, dtype=torch.float32),
            torch.zeros(b, dtype=torch.int32),
            torch.zeros(b, SL.CELLS, dtype=torch.int32),
            torch.zeros(b, SL.CELLS, dtype=torch.int32),
            torch.zeros(b, L.MAX_ROSTER_SLOTS, 2, dtype=torch.float32),
            torch.zeros(b, L.N_GLOBAL_SCALARS_S18, dtype=torch.float32),
            torch.zeros(k_tot, dtype=torch.int32),
            torch.zeros(k_tot, dtype=torch.int32),
            torch.zeros(k_tot, dtype=torch.int32),
            torch.zeros(k_tot, dtype=torch.float32),
            torch.zeros(k_tot, dtype=torch.int32),
            torch.zeros(k_tot, dtype=torch.float32),
        ),
        os.path.join(out_dir, "tier2.onnx"),
        input_names=[
            "yh_base", "ufinal48", "ureinf48", "utbl16", "uslot_fc", "ustat_b",
            "hidx", "nfinal", "nflags", "nreinf", "nscal",
            "k_slot", "k_src", "k_dst", "k_mv_scale", "k_sp_idx", "k_sp_mask",
        ],
        output_names=["logit", "value", "v2", "energy"],
        dynamic_axes={
            "yh_base": {0: "u"}, "ufinal48": {0: "u"}, "ureinf48": {0: "u"},
            "utbl16": {0: "u"}, "uslot_fc": {0: "u"}, "ustat_b": {0: "u"},
            "hidx": {0: "b"}, "nfinal": {0: "b"}, "nflags": {0: "b"},
            "nreinf": {0: "b"}, "nscal": {0: "b"},
            "k_slot": {0: "t"}, "k_src": {0: "t"}, "k_dst": {0: "t"},
            "k_mv_scale": {0: "t"}, "k_sp_idx": {0: "t"}, "k_sp_mask": {0: "t"},
            "logit": {0: "t"}, "value": {0: "t"}, "v2": {0: "b"}, "energy": {0: "b"},
        },
        opset_version=17,
        dynamo=False,
    )


def _run_folded_ort_dir(onnx_dir, rs, rtbl, case, k_sp_padded, so, providers):
    B = len(rs)
    hidx = np.arange(B, dtype=np.int32)
    sess_t0 = ort.InferenceSession(os.path.join(onnx_dir, "t0.onnx"), so, providers=providers)
    sess_t1 = ort.InferenceSession(os.path.join(onnx_dir, "tier1.onnx"), so, providers=providers)
    sess_t2 = ort.InferenceSession(os.path.join(onnx_dir, "tier2.onnx"), so, providers=providers)
    t0c, t0s, rf48, rr48, rtbl16, rsfc, rstb = sess_t0.run(None, {"roster_static": rs})
    v1, yh = sess_t1.run(
        None,
        {
            "rboard": case["rboard"],
            "rterr": case["rterr"],
            "rscal": case["rscal"],
            "rreinf": case["rreinf"],
            "rtbl": rtbl,
            "rt0_ctx": t0c,
        },
    )
    k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask = k_sp_padded
    lg, vl, v2, en = sess_t2.run(
        None,
        {
            "yh_base": yh,
            "ufinal48": rf48,
            "ureinf48": rr48,
            "utbl16": rtbl16,
            "uslot_fc": rsfc,
            "ustat_b": rstb,
            "hidx": hidx,
            "nfinal": case["nfinal"],
            "nflags": case["nflags"],
            "nreinf": case["nreinf"],
            "nscal": case["nscal"],
            "k_slot": k_slot,
            "k_src": k_src,
            "k_dst": k_dst,
            "k_mv_scale": k_mv_scale,
            "k_sp_idx": k_sp_idx,
            "k_sp_mask": k_sp_mask,
        },
    )
    assert np.all(np.isfinite(lg)) and np.all(np.isfinite(vl)), f"non-finite ORT output in {onnx_dir}"
    return {
        "t0_ctx": t0c,
        "t0_slot": t0s,
        "v1": v1,
        "logit": lg,
        "value": vl,
        "v2": v2,
        "energy": en,
    }


def _verify_opt_reload_and_step(opt_path, t0_new, net1_new, t2_new, case):
    """Verify widened `opt.pt` warm-loads cleanly via `L._try_load_opt_init` and runs 1 dummy AdamW step."""
    payload = torch.load(opt_path, map_location="cpu", weights_only=False)
    compat = payload["compat"]
    t0_c = copy.deepcopy(t0_new).train()
    n1_c = copy.deepcopy(net1_new).train()
    t2_c = copy.deepcopy(t2_new).train()
    tr_c = L.TrunkArb(n1_c)

    if compat.get("energy_only", False):
        main_named = [(f"t2.ehead.{n}", p) for n, p in t2_c.ehead.named_parameters()]
    elif compat.get("freeze_trunk", False):
        main_named = [(f"t2.{n}", p) for n, p in t2_c.named_parameters()]
    else:
        main_named = (
            [(f"t0.{n}", p) for n, p in t0_c.named_parameters()]
            + [(f"t2.{n}", p) for n, p in t2_c.named_parameters()]
            + [(f"net1.{n}", p) for n, p in n1_c.named_parameters()]
        )
    lr = float(compat.get("lr", 1e-4))
    wd = float(compat.get("wd", 1e-4))
    no_decay_1d = bool(compat.get("no_decay_1d", True))
    groups, group_names, group_shapes, _ = L._build_opt_groups([("main", main_named, lr)], wd, no_decay_1d)
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    exp_compat = L._opt_compat_dict(
        group_names,
        group_shapes,
        lr,
        wd,
        no_decay_1d,
        bool(compat.get("t2_per_record_norm", False)),
        compat.get("stage_weights", [1.0, 1.0, 1.0]),
        bool(compat.get("freeze_trunk", False)),
        bool(compat.get("energy_only", False)),
        L._bn_stats_crc(n1_c, t2_c, t0_c),
    )
    loaded, msg = L._try_load_opt_init(opt, opt_path, exp_compat, "cpu")
    assert loaded, f"widened opt.pt failed to warm-load: {msg}"

    # Snapshot step counts before 1 dummy optimizer step
    steps_before = {id(p): float(st["step"]) for p, st in opt.state.items() if "step" in st}

    # Run 1 dummy forward/backward/step on a 2-sample slice
    opt.zero_grad()
    rs_t = torch.from_numpy(case["rs15"][:2])
    rtbl_t = torch.from_numpy(case["rtbl15"][:2])
    rb_t = torch.from_numpy(case["rboard"][:2])
    rt_t = torch.from_numpy(case["rterr"][:2])
    rr_t = torch.from_numpy(case["rreinf"][:2])
    rsc_t = torch.from_numpy(case["rscal"][:2])
    nf_t = torch.from_numpy(case["nfinal"][:2])
    nfl_t = torch.from_numpy(case["nflags"][:2])
    nr_t = torch.from_numpy(case["nreinf"][:2])
    nsc_t = torch.from_numpy(case["nscal"][:2])

    ctx, slot = t0_c(rs_t)
    h, b_p, rstat = tr_c.forward_trunk_with_base(rb_t, rt_t, rsc_t, rr_t, rtbl_t, ctx)
    v_n, v_p = t2_c.forward_root_from_base(h, b_p, rstat, rsc_t, rr_t, ctx)
    lg, vl, v2, ex = t2_c(h, rb_t, rt_t, rtbl_t, ctx, slot, nf_t, nfl_t, nr_t, nsc_t)
    loss = (
        v_n.pow(2).mean()
        + v_p.pow(2).mean()
        + lg.pow(2).mean()
        + vl.pow(2).mean()
        + v2.pow(2).mean()
        + ex.pow(2).mean()
    )
    loss.backward()
    opt.step()

    for _, p in main_named:
        assert torch.isfinite(p).all(), "non-finite parameter after 1 dummy AdamW step"
    for p, st in opt.state.items():
        if "step" in st and id(p) in steps_before:
            assert float(st["step"]) == steps_before[id(p)] + 1.0, "AdamW step did not increment"
        for sk in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if sk in st:
                assert torch.isfinite(st[sk]).all(), f"non-finite AdamW {sk} after 1 dummy step"
    return {"loaded": True, "message": msg, "n_params": len(main_named)}


def verify_upgrade(
    src_dir,
    dst_dir,
    t0_old,
    trunk_old,
    t2_old,
    t0_new,
    trunk_new,
    t2_new,
    src_lat,
    cfg,
    batch=8,
    seed=20261208,
    fp64_tol=1e-12,
    fp32_tol=1e-5,
    fp16_tol=1e-3,
):
    """Verify exact numerical parity between `d_unit=13` `--src` and `d_unit=15` `--dst`:
      - `< 1e-12` max abs diff in PyTorch FP64 (`t0`, `t1`, `t2` all outputs + `forward_energy`)
      - `< 1e-5`  max abs diff in PyTorch FP32 & CPU ORT FP32
      - `< 1e-3`  max abs diff in FP16 folded ONNX (CPU ORT)
      - ZERO forbidden TRT-10 ops and exact `d_unit=15` / `d_unit_pad=16` ONNX input dims
      - `opt.pt` warm-load + 1 dummy AdamW step (if `dst/opt.pt` exists)
    """
    # 0. Inspect exported ONNX contracts in dst_dir
    for fn in ("t0.onnx", "tier1.onnx", "tier2.onnx"):
        m = onnx.load(os.path.join(dst_dir, fn))
        ops = {n.op_type for n in m.graph.node}
        for forbidden in FORBIDDEN_TRT10_OPS:
            assert forbidden not in ops, f"{fn} contains forbidden TRT-10 op {forbidden}"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]

    s_t0 = ort.InferenceSession(os.path.join(dst_dir, "t0.onnx"), so, providers=providers)
    s_t1 = ort.InferenceSession(os.path.join(dst_dir, "tier1.onnx"), so, providers=providers)
    s_t2 = ort.InferenceSession(os.path.join(dst_dir, "tier2.onnx"), so, providers=providers)
    t0_in_shape = s_t0.get_inputs()[0].shape
    assert t0_in_shape[1:] == [L.MAX_ROSTER_SLOTS, NEW_D_UNIT + 2], f"bad t0.onnx input shape {t0_in_shape}"
    t1_in_by_name = {i.name: i.shape for i in s_t1.get_inputs()}
    assert t1_in_by_name["rtbl"][1:] == [L.MAX_ROSTER_SLOTS, NEW_D_UNIT], f"bad tier1.onnx rtbl shape {t1_in_by_name['rtbl']}"
    t2_in_by_name = {i.name: i.shape for i in s_t2.get_inputs()}
    assert t2_in_by_name["utbl16"][1:] == [L.MAX_ROSTER_SLOTS, L.D_UNIT_PAD], f"bad tier2.onnx utbl16 shape {t2_in_by_name['utbl16']}"
    del s_t0, s_t1, s_t2

    rng = np.random.default_rng(seed)
    case = _build_legacy_parity_batch(rng, batch=batch)
    B = int(batch)
    K_real = len(case["kid"])
    K_pad = 16

    k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask = L.pack_arb_sparse_kids(case["kid"])
    k_sp_padded = (
        np.concatenate([k_slot, np.zeros(K_pad, dtype=np.int32)]),
        np.concatenate([k_src, np.zeros(K_pad, dtype=np.int32)]),
        np.concatenate([k_dst, np.zeros(K_pad, dtype=np.int32)]),
        np.concatenate([k_mv_scale, np.zeros(K_pad, dtype=np.float32)]),
        np.concatenate([k_sp_idx, np.zeros(K_pad, dtype=np.int32)]),
        np.concatenate([k_sp_mask, np.zeros(K_pad, dtype=np.float32)]),
    )

    def _run_pt(t0_m, tr_m, t2_m, rs_np, rtbl_np, dtype):
        rs_t = torch.from_numpy(rs_np).to(dtype=dtype)
        rtbl_t = torch.from_numpy(rtbl_np).to(dtype=dtype)
        rb_t = torch.from_numpy(case["rboard"])
        rt_t = torch.from_numpy(case["rterr"])
        rr_t = torch.from_numpy(case["rreinf"]).to(dtype=dtype)
        rsc_t = torch.from_numpy(case["rscal"]).to(dtype=dtype)
        nf_t = torch.from_numpy(case["nfinal"])
        nfl_t = torch.from_numpy(case["nflags"])
        nr_t = torch.from_numpy(case["nreinf"]).to(dtype=dtype)
        nsc_t = torch.from_numpy(case["nscal"]).to(dtype=dtype)
        kid_t = torch.from_numpy(case["kid"]).long()
        grp_t = torch.arange(B, dtype=torch.int64)

        with torch.no_grad():
            ctx, slot = t0_m(rs_t)
            if cfg["t1_trunk"]:
                h, v1_raw = tr_m(rb_t, rt_t, rsc_t, rr_t, rtbl_t, ctx)
            else:
                h, b_p, rstat = tr_m.forward_trunk_with_base(rb_t, rt_t, rsc_t, rr_t, rtbl_t, ctx)
                v_n, v_p = t2_m.forward_root_from_base(h, b_p, rstat, rsc_t, rr_t, ctx)
                v1_raw = v_n if cfg["t1_node"] else v_p
            lg, vl, v2_raw, ex = t2_m(h, rb_t, rt_t, rtbl_t, ctx, slot, nf_t, nfl_t, nr_t, nsc_t)
            planes = t2_m.expand_planes(rb_t, rt_t, rtbl_t, nf_t, nfl_t)
            fe = t2_m.forward_energy(h, grp_t, planes, nsc_t, nr_t, rtbl_t, ctx)
            return {
                "t0_ctx": ctx,
                "t0_slot": slot,
                "h": h,
                "v1_raw": v1_raw,
                "v1_prob": torch.sigmoid(v1_raw),
                "logit": lg.reshape(-1)[kid_t],
                "value": torch.sigmoid(vl.reshape(-1)[kid_t]),
                "v2_prob": torch.sigmoid(v2_raw),
                "energy": ex[:, 1],
                "forward_energy": fe,
            }

    # 1. PyTorch FP64 parity (< 1e-12)
    t0_old_64 = copy.deepcopy(t0_old).double().eval()
    tr_old_64 = copy.deepcopy(trunk_old).double().eval()
    t2_old_64 = copy.deepcopy(t2_old).double().eval()
    t0_new_64 = copy.deepcopy(t0_new).double().eval()
    tr_new_64 = copy.deepcopy(trunk_new).double().eval()
    t2_new_64 = copy.deepcopy(t2_new).double().eval()
    out_old_64 = _run_pt(t0_old_64, tr_old_64, t2_old_64, case["rs13"], case["rtbl13"], torch.float64)
    out_new_64 = _run_pt(t0_new_64, tr_new_64, t2_new_64, case["rs15"], case["rtbl15"], torch.float64)
    fp64_diffs = {k: float((out_new_64[k] - out_old_64[k]).abs().max()) for k in out_old_64}

    # 2. PyTorch FP32 parity (< 1e-5, with +2e-6*ref_max allowance for unbounded activations/logits)
    out_old_32 = _run_pt(t0_old, trunk_old, t2_old, case["rs13"], case["rtbl13"], torch.float32)
    out_new_32 = _run_pt(t0_new, trunk_new, t2_new, case["rs15"], case["rtbl15"], torch.float32)
    fp32_diffs = {k: float((out_new_32[k] - out_old_32[k]).abs().max()) for k in out_old_32}
    fp32_refs = {k: float(out_old_32[k].abs().max()) for k in out_old_32}

    # 3. CPU ORT FP32 parity (< 1e-5, with +2e-6*ref_max allowance for unbounded logits/energy)
    with tempfile.TemporaryDirectory() as td_f32:
        d_src32 = os.path.join(td_f32, "src32")
        d_dst32 = os.path.join(td_f32, "dst32")
        os.makedirs(d_src32)
        os.makedirs(d_dst32)
        _export_folded_fp32_onnx(t0_old, trunk_old, t2_old, d_src32, cfg)
        _export_folded_fp32_onnx(t0_new, trunk_new, t2_new, d_dst32, cfg)
        ort32_old = _run_folded_ort_dir(d_src32, case["rs13"], case["rtbl13"], case, k_sp_padded, so, providers)
        ort32_new = _run_folded_ort_dir(d_dst32, case["rs15"], case["rtbl15"], case, k_sp_padded, so, providers)
    ort_fp32_diffs = {}
    ort_fp32_refs = {}
    for k in ort32_old:
        a = ort32_new[k][:K_real] if k in ("logit", "value") else ort32_new[k]
        b = ort32_old[k][:K_real] if k in ("logit", "value") else ort32_old[k]
        ort_fp32_diffs[k] = float(np.max(np.abs(a - b)))
        ort_fp32_refs[k] = float(np.max(np.abs(b)))

    # 4. CPU ORT FP16 folded ONNX parity (< 1e-3): actual exported dst vs src
    ort16_new = _run_folded_ort_dir(dst_dir, case["rs15"], case["rtbl15"], case, k_sp_padded, so, providers)
    src_has_folded = (
        bool(src_lat.get("arb_folded"))
        and not bool(src_lat.get("t1_int8"))
        and all(os.path.exists(os.path.join(src_dir, fn)) for fn in ("t0.onnx", "tier1.onnx", "tier2.onnx"))
    )
    if src_has_folded:
        ort16_old = _run_folded_ort_dir(src_dir, case["rs13"], case["rtbl13"], case, k_sp_padded, so, providers)
    else:
        with tempfile.TemporaryDirectory() as td_src16:
            L.export_onnx_arb(
                t0_old, trunk_old, t2_old, td_src16, dev="cpu",
                value_prior_tau=cfg["value_prior_tau"], t1_node=cfg["t1_node"], t1_trunk=cfg["t1_trunk"], folded=True, compact=False,
            )
            ort16_old = _run_folded_ort_dir(td_src16, case["rs13"], case["rtbl13"], case, k_sp_padded, so, providers)

    ort_fp16_diffs = {}
    for k in ort16_old:
        a = ort16_new[k][:K_real] if k in ("logit", "value") else ort16_new[k]
        b = ort16_old[k][:K_real] if k in ("logit", "value") else ort16_old[k]
        ort_fp16_diffs[k] = float(np.max(np.abs(a - b)))

    print("[verify] PyTorch FP64 max_abs (tol < {:.0e}): {}".format(
        fp64_tol, ", ".join(f"{k}={v:.2e}" for k, v in fp64_diffs.items())
    ))
    print("[verify] PyTorch FP32 max_abs (tol < {:.0e}): {}".format(
        fp32_tol, ", ".join(f"{k}={v:.2e}" for k, v in fp32_diffs.items())
    ))
    print("[verify] ORT CPU FP32 max_abs (tol < {:.0e}): {}".format(
        fp32_tol, ", ".join(f"{k}={v:.2e}" for k, v in ort_fp32_diffs.items())
    ))
    print("[verify] ORT CPU FP16 folded  (tol < {:.0e}): {}".format(
        fp16_tol, ", ".join(f"{k}={v:.2e}" for k, v in ort_fp16_diffs.items())
    ))

    unbounded = {"h", "logit", "energy", "forward_energy"}
    for k, v in fp64_diffs.items():
        assert v < fp64_tol, f"PyTorch FP64 parity FAILED on {k}: {v:.3e} >= {fp64_tol:.3e}"
    for k, v in fp32_diffs.items():
        lim = fp32_tol + 2e-6 * fp32_refs[k] if k in unbounded else fp32_tol
        assert v < lim, f"PyTorch FP32 parity FAILED on {k}: {v:.3e} >= {lim:.3e} (ref_max={fp32_refs[k]:.2f})"
    for k, v in ort_fp32_diffs.items():
        lim = fp32_tol + 2e-6 * ort_fp32_refs[k] if k in unbounded else fp32_tol
        assert v < lim, f"ORT FP32 parity FAILED on {k}: {v:.3e} >= {lim:.3e} (ref_max={ort_fp32_refs[k]:.2f})"
    for k, v in ort_fp16_diffs.items():
        assert v < fp16_tol, f"ORT FP16 folded parity FAILED on {k}: {v:.3e} >= {fp16_tol:.3e}"

    opt_check = None
    dst_opt = os.path.join(dst_dir, "opt.pt")
    if os.path.exists(dst_opt):
        opt_check = _verify_opt_reload_and_step(dst_opt, t0_new, trunk_new.net, t2_new, case)
        print(f"[verify] opt.pt warm-load & 1 dummy AdamW step: OK ({opt_check['message']})")

    return {
        "fp64": fp64_diffs,
        "fp32": fp32_diffs,
        "ort_fp32": ort_fp32_diffs,
        "ort_fp16": ort_fp16_diffs,
        "opt_check": opt_check,
    }


def upgrade_dir(src_dir, dst_dir, overwrite=False, verify=False, seed=20261208, batch=8):
    src_abs = os.path.abspath(src_dir)
    dst_abs = os.path.abspath(dst_dir)
    if src_abs == dst_abs:
        raise ValueError("--dst must differ from --src (never modify --src in place)")
    if os.path.exists(dst_abs):
        if not overwrite:
            raise FileExistsError(f"destination already exists: {dst_abs} (pass --overwrite to replace)")
        shutil.rmtree(dst_abs)

    t0_old, net1_old, trunk_old, t2_old, src_meta, src_lat, cfg = _load_src_arb24(src_abs)
    t0_new, net1_new, t2_new, specs, widened_weights = upgrade_models(t0_old, net1_old, t2_old, cfg)
    trunk_new = L.TrunkArb(net1_new, update_unused_head_bn=not cfg["t1_trunk"]).eval()

    src_opt = os.path.join(src_abs, "opt.pt")
    opt_new_payload = None
    widened_opt = []
    if os.path.exists(src_opt):
        opt_old_payload = torch.load(src_opt, map_location="cpu", weights_only=False)
        opt_new_payload, widened_opt = widen_opt_payload(opt_old_payload, t0_new, net1_new, t2_new, specs)

    os.makedirs(dst_abs, exist_ok=True)
    torch.save(t0_new.state_dict(), os.path.join(dst_abs, "t0.pt"))
    torch.save(net1_new.state_dict(), os.path.join(dst_abs, "net.pt"))
    torch.save(t2_new.state_dict(), os.path.join(dst_abs, "t2.pt"))
    if opt_new_payload is not None:
        torch.save(opt_new_payload, os.path.join(dst_abs, "opt.pt"))

    L.export_onnx_arb(
        t0_new,
        trunk_new,
        t2_new,
        dst_abs,
        dev="cpu",
        value_prior_tau=cfg["value_prior_tau"],
        t1_node=cfg["t1_node"],
        t1_trunk=cfg["t1_trunk"],
        folded=True,
        compact=False,
    )
    if cfg["prior_temp"] is not None:
        lp = os.path.join(dst_abs, "lattice.json")
        with open(lp) as f:
            lj = json.load(f)
        lj["prior_temp"] = cfg["prior_temp"]
        with open(lp, "w") as f:
            json.dump(lj, f)

    out_meta = dict(src_meta)
    out_meta.update(
        {
            "upgraded_from": src_abs,
            "upgraded_d_unit_from": OLD_D_UNIT,
            "arb_roster": True,
            "t0_ctx_dim": L.T0_CTX_DIM,
            "t0_slot_dim": L.T0_SLOT_DIM,
            "lv_slots": L.LV_SLOTS_ARB,
            "n_global_scalars": L.N_GLOBAL_SCALARS_S18,
            "per_side_necro": False,
            "d_unit": int(NEW_D_UNIT),
            "d_unit_pad": int(L.D_UNIT_PAD),
            "max_roster_slots": L.MAX_ROSTER_SLOTS,
            "max_kids": L.ARB_MAX_KIDS,
            "lview": True,
            "lview_v2": True,
            "t1_arch": cfg["t1_arch"],
            "arch": cfg["arch"],
            "norm": cfg["norm"],
            "gpool": cfg["gpool"],
            "gpool_se": cfg["gpool_se"],
            "hex_planes": cfg["hex_planes"],
            "t1_rich_head": cfg["t1_rich_head"],
            "pos_tf": cfg["pos_tf"],
            "vhead_res": cfg["vhead_res"],
            "kid_move_gather": cfg["kid_move_gather"],
            "kid_adv": cfg["kid_adv"],
            "energy_arch": cfg["energy_arch"],
            "t1_node": cfg["t1_node"],
            "t1_trunk": cfg["t1_trunk"],
        }
    )
    if opt_new_payload is not None:
        out_meta["opt_widened_d_unit"] = True
    with open(os.path.join(dst_abs, "meta.json"), "w") as f:
        json.dump(out_meta, f, indent=1)

    print(f"upgraded {src_abs} -> {dst_abs} (d_unit: {OLD_D_UNIT} -> {NEW_D_UNIT}, d_unit_pad={L.D_UNIT_PAD})")
    for nm, old_sh, new_sh in widened_weights:
        print(f"  widened weight: {nm}: {old_sh} -> {new_sh}")
    if opt_new_payload is not None:
        print(f"  widened opt.pt: {len(widened_opt)} AdamW param state(s) updated; bn_stats_crc preserved")

    verify_res = None
    if verify:
        verify_res = verify_upgrade(
            src_abs,
            dst_abs,
            t0_old,
            trunk_old,
            t2_old,
            t0_new,
            trunk_new,
            t2_new,
            src_lat,
            cfg,
            batch=batch,
            seed=seed,
        )
    return {
        "widened_weights": widened_weights,
        "widened_opt": widened_opt,
        "verify": verify_res,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Lossless warm-start surgery widening arb24 checkpoint from D_UNIT=13 to D_UNIT=15 (flurry, blink)."
    )
    ap.add_argument("--src", required=True, help="source d_unit=13 arb24 checkpoint dir (never modified)")
    ap.add_argument("--dst", required=True, help="destination d_unit=15 checkpoint dir")
    ap.add_argument("--overwrite", action="store_true", help="overwrite --dst if it already exists")
    ap.add_argument("--verify", action="store_true", help="verify FP64 (<1e-12), FP32/ORT (<1e-5), FP16 folded (<1e-3) parity + opt.pt step")
    ap.add_argument("--seed", type=int, default=20261208, help="RNG seed for --verify")
    ap.add_argument("--batch", type=int, default=8, help="batch size for --verify (default 8)")
    args = ap.parse_args()
    upgrade_dir(
        args.src,
        args.dst,
        overwrite=args.overwrite,
        verify=args.verify,
        seed=args.seed,
        batch=args.batch,
    )


if __name__ == "__main__":
    main()
