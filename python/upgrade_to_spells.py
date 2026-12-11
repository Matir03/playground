#!/usr/bin/env python3
"""Lossless warm-start surgery widening `arb24` checkpoints to Spell Era:
  - Legacy Wave 1/2: `s36/k73/d15/flags6 -> s50/k98/d16/dur10/flags6`
  - Full-46 (`--full46`): `s36/k73/d15/flags6 -> s50/k104/d20/dur21/flags8`
  - Full-46 from W1/W2 (auto or `--full46`): `s50/k98/d16/dur10/flags6 -> s50/k104/d20/dur21/flags8`
with `< 1e-6` FP32 parity and `< 1e-12` FP64 step-0 identity on all existing positions!

Strictly CPU-only (forces `CUDA_VISIBLE_DEVICES=""` before importing torch/onnxruntime).
NEVER modifies `--src` in place; refuses existing `--dst` unless `--overwrite` is given.

Usage:
  CUDA_VISIBLE_DEVICES="" python3 python/upgrade_to_spells.py \\
      --src data/models/minions/board10/nets/gen660 \\
      --dst /tmp/test_full46 \\
      --full46 --verify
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
import reexport_arb24_fast as REX  # noqa: E402

OLD_D_UNIT = L.D_UNIT  # 15
NEW_D_UNIT = L.D_UNIT_SPELLS  # 16
FULL_D_UNIT = L.D_UNIT_SPELLS_FULL  # 20
OLD_N_SCALARS = L.N_GLOBAL_SCALARS_S36  # 36
NEW_N_SCALARS = L.N_GLOBAL_SCALARS_S50  # 50
N_ADDED_SCALARS = NEW_N_SCALARS - OLD_N_SCALARS  # 14
OLD_LV_SLOTS = L.LV_SLOTS_ARB_K73  # 73
NEW_LV_SLOTS = L.LV_SLOTS_SPELLS_K98  # 98
FULL_LV_SLOTS = L.LV_SLOTS_SPELLS_K104  # 104
N_ADDED_SLOTS = NEW_LV_SLOTS - OLD_LV_SLOTS  # 25
FULL_DUR_FEAT_DIM = L.DUR_FEAT_DIM_FULL  # 21
FULL_FLAGS_DIM = L.FLAGS_DIM_FULL  # 8


def insert_multi_slices(tensor, dim, insertions, use_seed=False):
    """Insert multiple zero (or seeded) blocks along `dim` specified in ascending `old_idx` order.

    `insertions`: list of `(old_idx, n_add, seed_idx)` sorted by `old_idx` (`0 <= old_idx <= old_sz`).
    When `use_seed=False`, inserted slices are exact `0.0`.
    When `use_seed=True`, each inserted block clones `tensor` at `seed_idx` repeated `n_add` times.
    """
    dim = int(dim)
    old_sz = int(tensor.shape[dim])
    ins_sorted = sorted((int(oi), int(na), int(si)) for oi, na, si in insertions if int(na) > 0)
    tot_add = sum(na for _, na, _ in ins_sorted)
    new_shape = list(tensor.shape)
    new_shape[dim] = old_sz + tot_add
    out = torch.zeros(new_shape, dtype=tensor.dtype, device=tensor.device)

    prev_old = 0
    cur_new = 0
    for old_idx, n_add, seed_idx in ins_sorted:
        assert prev_old <= old_idx <= old_sz, (prev_old, old_idx, old_sz)
        seg_len = old_idx - prev_old
        if seg_len > 0:
            sl_old = [slice(None)] * tensor.ndim
            sl_new = [slice(None)] * tensor.ndim
            sl_old[dim] = slice(prev_old, old_idx)
            sl_new[dim] = slice(cur_new, cur_new + seg_len)
            out[tuple(sl_new)] = tensor[tuple(sl_old)]
            cur_new += seg_len
        if use_seed:
            assert 0 <= seed_idx < old_sz, (seed_idx, old_sz)
            sl_seed = [slice(None)] * tensor.ndim
            sl_seed[dim] = slice(seed_idx, seed_idx + 1)
            reps = [1] * tensor.ndim
            reps[dim] = n_add
            sl_ins = [slice(None)] * tensor.ndim
            sl_ins[dim] = slice(cur_new, cur_new + n_add)
            out[tuple(sl_ins)] = tensor[tuple(sl_seed)].repeat(*reps)
        cur_new += n_add
        prev_old = old_idx

    rem = old_sz - prev_old
    if rem > 0:
        sl_old = [slice(None)] * tensor.ndim
        sl_new = [slice(None)] * tensor.ndim
        sl_old[dim] = slice(prev_old, old_sz)
        sl_new[dim] = slice(cur_new, cur_new + rem)
        out[tuple(sl_new)] = tensor[tuple(sl_old)]
        cur_new += rem
    assert cur_new == old_sz + tot_add, (cur_new, old_sz + tot_add)
    return out


def widen_kid_rows(tensor, old_slots, new_slots, mode="param", pol_seed_idx=0, val_seed_idx=None):
    """Widen `t2.kid.weight` / `t2.kid.bias` (or their AdamW moments) along dim=0 from `2*old_slots` to `2*new_slots`."""
    os_ = int(old_slots)
    ns_ = int(new_slots)
    n_add = ns_ - os_
    assert n_add > 0 and int(tensor.shape[0]) == 2 * os_, (tensor.shape, os_, ns_)
    if val_seed_idx is None:
        val_seed_idx = os_
    new_shape = list(tensor.shape)
    new_shape[0] = 2 * ns_
    out = torch.zeros(new_shape, dtype=tensor.dtype, device=tensor.device)

    out[:os_] = tensor[:os_]
    out[ns_ : ns_ + os_] = tensor[os_ : 2 * os_]

    reps = [n_add] + [1] * (tensor.ndim - 1)
    if mode == "param":
        out[ns_ + os_ : 2 * ns_] = tensor[val_seed_idx : val_seed_idx + 1].repeat(*reps)
    elif mode == "exp_avg":
        pass
    elif mode == "exp_avg_sq":
        out[os_:ns_] = tensor[pol_seed_idx : pol_seed_idx + 1].repeat(*reps)
        out[ns_ + os_ : 2 * ns_] = tensor[val_seed_idx : val_seed_idx + 1].repeat(*reps)
    else:
        raise ValueError(f"unknown widen_kid_rows mode={mode!r}")
    return out


def build_spells_widen_specs(
    c_trunk,
    hex_planes,
    old_d_unit=OLD_D_UNIT,
    new_d_unit=NEW_D_UNIT,
    old_n_scalars=OLD_N_SCALARS,
    new_n_scalars=NEW_N_SCALARS,
    old_lv_slots=OLD_LV_SLOTS,
    new_lv_slots=NEW_LV_SLOTS,
    old_flags_dim=L.FLAGS_DIM_LEGACY,
    new_flags_dim=L.FLAGS_DIM_LEGACY,
    old_dur_feat_dim=None,
    new_dur_feat_dim=L.DUR_FEAT_DIM,
):
    """Derive exact surgery specs for all widened tensors across:
      - `s36/k73/d15/flags6 -> s50/k98/d16/dur10/flags6` (7 widened tensors)
      - `s36/k73/d15/flags6 -> s50/k104/d20/dur21/flags8` (7 widened tensors)
      - `s50/k98/d16/dur10/flags6 -> s50/k104/d20/dur21/flags8` (10 widened tensors: +3 dur10->dur21)."""
    d = int(old_d_unit)
    dn = int(new_d_unit)
    add_d = dn - d
    assert add_d > 0, (d, dn)
    ns_old = int(old_n_scalars)
    ns_new = int(new_n_scalars)
    add_ns = ns_new - ns_old
    assert add_ns >= 0, (ns_old, ns_new)
    ls_old = int(old_lv_slots)
    ls_new = int(new_lv_slots)
    add_ls = ls_new - ls_old
    assert add_ls > 0, (ls_old, ls_new)
    fl_old = int(old_flags_dim)
    fl_new = int(new_flags_dim)
    add_fl = fl_new - fl_old
    assert add_fl >= 0, (fl_old, fl_new)

    c = int(c_trunk)
    h_p = L.HEX_PLANES_COUNT if hex_planes else 0
    old_pos = ns_old - 3

    specs = {}

    # 1. t0.in_proj.weight: [64, d + 2] -> [64, dn + 2] (insert +add_d cols right before can_buy_me, can_buy_opp)
    specs["t0.in_proj.weight"] = {
        "kind": "multi_insert",
        "dim": 1,
        "old_size": d + 2,
        "new_size": dn + 2,
        "insertions": [(d, add_d, 11)],
    }

    # 2. net1.stem.0.weight
    bp = 2 * d + 2
    sc_end = bp + old_pos
    rm_end = sc_end + d
    ro_end = rm_end + d
    t1_old_sz = ro_end + 1 + h_p + L.T0_CTX_DIM + L.ARB_REINF_ORD_DIM
    t1_ins = [
        (d, add_d, 11),
        (2 * d, add_d, d + 11),
    ]
    if add_ns > 0:
        t1_ins.append((sc_end, add_ns, bp + 13))
    t1_ins.extend([
        (rm_end, add_d, sc_end + 11),
        (ro_end, add_d, rm_end + 11),
    ])
    specs["net1.stem.0.weight"] = {
        "kind": "multi_insert",
        "dim": 1,
        "old_size": t1_old_sz,
        "new_size": t1_old_sz + sum(x[1] for x in t1_ins),
        "insertions": t1_ins,
    }

    # 3. t2.inp.0.weight (insert +add_fl right before nscal_start per Carbon #1618 M8.4!)
    t2_planes = 3 * d + 2 + fl_old
    fin_start = c + bp + 4
    fin_end = fin_start + d
    nscal_start = c + t2_planes
    nscal_end = nscal_start + ns_old
    t2_rm_end = nscal_end + d
    t2_ro_end = t2_rm_end + d
    t2_ins = [
        (c + d, add_d, c + 11),
        (c + 2 * d, add_d, c + d + 11),
        (fin_end, add_d, fin_start + 11),
    ]
    if add_fl > 0:
        t2_ins.append((nscal_start, add_fl, nscal_start - 1))
    if add_ns > 0:
        t2_ins.append((nscal_end, add_ns, nscal_start + 16))
    t2_ins.extend([
        (t2_rm_end, add_d, nscal_end + 11),
        (t2_ro_end, add_d, t2_rm_end + 11),
    ])
    specs["t2.inp.0.weight"] = {
        "kind": "multi_insert",
        "dim": 1,
        "old_size": t2_ro_end,
        "new_size": t2_ro_end + sum(x[1] for x in t2_ins),
        "insertions": t2_ins,
    }

    # 4. t2.spawn_gather.stat_q.weight: [2*d, ch, 1, 1] -> [2*dn, ch, 1, 1]
    specs["t2.spawn_gather.stat_q.weight"] = {
        "kind": "multi_insert",
        "dim": 0,
        "old_size": 2 * d,
        "new_size": 2 * dn,
        "insertions": [(d, add_d, 11), (2 * d, add_d, d + 11)],
    }

    # 5. t2.spawn_gather.stat_b.weight: [2, d] -> [2, dn]
    specs["t2.spawn_gather.stat_b.weight"] = {
        "kind": "multi_insert",
        "dim": 1,
        "old_size": d,
        "new_size": dn,
        "insertions": [(d, add_d, 11)],
    }

    # 6 & 7. t2.kid.weight & t2.kid.bias: 2*ls_old -> 2*ls_new
    kid_spec = {
        "kind": "kid_rows",
        "dim": 0,
        "old_size": 2 * ls_old,
        "new_size": 2 * ls_new,
        "old_slots": ls_old,
        "new_slots": ls_new,
        "n_add": add_ls,
        "pol_seed_idx": 0,
        "val_seed_idx": ls_old,
    }
    specs["t2.kid.weight"] = dict(kid_spec)
    specs["t2.kid.bias"] = dict(kid_spec)

    # 8, 9, 10 (when upgrading from existing W1/W2 spells dur10 -> Full-46 dur21)
    if old_dur_feat_dim is not None and int(new_dur_feat_dim) > int(old_dur_feat_dim):
        od = int(old_dur_feat_dim)
        nd = int(new_dur_feat_dim)
        add_dur = nd - od
        dur_spec = {
            "kind": "multi_insert",
            "dim": 1,
            "old_size": od,
            "new_size": nd,
            "insertions": [(od, add_dur, od - 1)],
        }
        specs["net1.rdur_proj.weight"] = dict(dur_spec)
        specs["t2.rdur_to_inp.weight"] = dict(dur_spec)
        specs["t2.ndur_to_inp.weight"] = dict(dur_spec)

    return specs


def load_source_checkpoint(src_dir):
    """Load an existing `s36/k73/d15` OR `s50/k98/d16/dur10/flags6` `arb24` checkpoint on CPU."""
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
        raise ValueError(f"{src_dir} is not an arb24 checkpoint (missing arb_roster=true)")

    t0_pt = os.path.join(src_dir, "t0.pt")
    n1_pt = os.path.join(src_dir, "net.pt")
    t2_pt = os.path.join(src_dir, "t2.pt")
    for p in (t0_pt, n1_pt, t2_pt):
        if not os.path.exists(p):
            raise FileNotFoundError(f"missing required checkpoint file: {p}")

    t0_sd = torch.load(t0_pt, map_location="cpu", weights_only=False)
    n1_sd = torch.load(n1_pt, map_location="cpu", weights_only=False)
    t2_sd = torch.load(t2_pt, map_location="cpu", weights_only=False)

    d_unit = int(t0_sd["in_proj.weight"].shape[1]) - 2
    hex_planes = bool(meta.get("hex_planes", False))
    flags_dim = L.infer_arb_flags_dim(
        t2_sd=t2_sd, n1_sd=n1_sd, d_unit=d_unit, hex_planes=hex_planes, meta=meta, lat=lat
    )
    ns, psn = L.infer_arb_scalar_cfg(
        t2_sd=t2_sd, n1_sd=n1_sd, d_unit=d_unit, hex_planes=hex_planes, meta=meta, lat=lat, flags_dim=flags_dim
    )
    ls = L.infer_arb_lv_slots(t2_sd=t2_sd, meta=meta, lat=lat, n_global_scalars=ns)
    old_spells = (ns == L.N_GLOBAL_SCALARS_S50 and ls >= L.LV_SLOTS_SPELLS_K98)
    dur_feat_dim = (
        L.infer_arb_dur_feat_dim(t2_sd=t2_sd, n1_sd=n1_sd, meta=meta, lat=lat, lv_slots=ls, d_unit=d_unit)
        if old_spells
        else None
    )

    is_s36 = (d_unit == OLD_D_UNIT and ns == OLD_N_SCALARS and psn and ls == OLD_LV_SLOTS and flags_dim == L.FLAGS_DIM_LEGACY)
    is_w1 = (
        d_unit == NEW_D_UNIT
        and ns == NEW_N_SCALARS
        and psn
        and ls == NEW_LV_SLOTS
        and flags_dim == L.FLAGS_DIM_LEGACY
        and dur_feat_dim == L.DUR_FEAT_DIM
    )
    if not (is_s36 or is_w1):
        raise ValueError(
            f"expected source s36/k73/d15 or s50/k98/d16/dur10/flags6 checkpoint, got "
            f"(d_unit={d_unit}, n_scalars={ns}, per_side_necro={psn}, lv_slots={ls}, "
            f"dur_feat_dim={dur_feat_dim}, flags_dim={flags_dim}) in {src_dir}"
        )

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
        "d_unit": d_unit,
        "n_global_scalars": ns,
        "lv_slots": ls,
        "flags_dim": flags_dim,
        "dur_feat_dim": dur_feat_dim,
        "spells_enabled": old_spells,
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
        t0_old = L.RosterT0Net(d_unit=d_unit)
        t0_old.load_state_dict(t0_sd, strict=True)
        t0_old.eval()

        net1_old = L.build_t1_arb(
            t1_arch, hex_planes=hex_planes, rich_head=t1_rich_head, pos_tf=pos_tf,
            d_unit=d_unit, n_global_scalars=ns, per_side_necro=True,
            dur_feat_dim=dur_feat_dim,
        )
        net1_old.load_state_dict(n1_sd, strict=True)
        net1_old.eval()
        trunk_old = L.TrunkArb(net1_old, update_unused_head_bn=not t1_trunk).eval()

        c_trunk = int(net1_old.stem[0].out_channels)
        ch, blocks, heads = L.parse_arch(t2_arch)
        t2_old = L.T2NetArb(
            c_trunk, ch, blocks, lview=True, heads=heads,
            energy_arch=energy_arch, vhead_res=vhead_res,
            kid_move_gather=kid_move_gather, kid_adv=kid_adv,
            d_unit=d_unit, n_global_scalars=ns, per_side_necro=True, lv_slots=ls,
            dur_feat_dim=dur_feat_dim, flags_dim=flags_dim,
        )
        t2_old.load_state_dict(t2_sd, strict=True)
        t2_old.eval()
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    return t0_old, net1_old, trunk_old, t2_old, meta, lat, cfg


# Backward-compatible alias for legacy callers
load_s36_checkpoint = load_source_checkpoint


_NEW_SPELL_PREFIXES = (
    "spell_enc.",
    "spell_film.",
    "rdur_proj.",
    "rdur_to_inp.",
    "ndur_to_inp.",
    "spell_to_inp.",
    "spell_gather.",
)


def _copy_and_widen_sd(old_sd, new_sd, prefix, specs):
    """Copy all existing tensors from `old_sd` -> `new_sd`, widening keys in `specs`,
    keeping fresh init ONLY for brand-new spell submodule keys (`_NEW_SPELL_PREFIXES`)."""
    old_keys = set(old_sd.keys())
    new_keys = set(new_sd.keys())
    extra_old = sorted(old_keys - new_keys)
    if extra_old:
        raise ValueError(f"{prefix} state_dict has unexpected old keys missing from new model: {extra_old}")
    extra_new = sorted(new_keys - old_keys)
    for k in extra_new:
        if not any(k.startswith(p) for p in _NEW_SPELL_PREFIXES):
            raise ValueError(f"{prefix} unexpected brand-new non-spell key {k!r}")

    out = {}
    widened = []
    for k, v_exp in new_sd.items():
        if k not in old_sd:
            out[k] = v_exp.detach().clone()
            continue
        v_old = old_sd[k]
        full_name = f"{prefix}.{k}"
        if full_name in specs:
            sp = specs[full_name]
            assert int(v_old.shape[sp["dim"]]) == sp["old_size"], (full_name, v_old.shape, sp)
            if sp["kind"] == "multi_insert":
                v_w = insert_multi_slices(v_old, sp["dim"], sp["insertions"], use_seed=False)
                detail = ", ".join(f"+{na}@old[{oi}]" for oi, na, _ in sp["insertions"])
            elif sp["kind"] == "kid_rows":
                v_w = widen_kid_rows(
                    v_old, sp["old_slots"], sp["new_slots"], mode="param",
                    pol_seed_idx=sp["pol_seed_idx"], val_seed_idx=sp["val_seed_idx"],
                )
                detail = (
                    f"pol[{sp['old_slots']}..{sp['new_slots']}]=0.0, "
                    f"val[{sp['new_slots'] + sp['old_slots']}..{2 * sp['new_slots']}]=clone[{sp['val_seed_idx']}]"
                )
            else:
                raise ValueError(f"unknown spec kind {sp['kind']!r}")
            assert tuple(v_w.shape) == tuple(v_exp.shape), (full_name, v_w.shape, v_exp.shape)
            out[k] = v_w
            widened.append((full_name, list(v_old.shape), list(v_w.shape), detail))
        else:
            assert tuple(v_old.shape) == tuple(v_exp.shape), (full_name, v_old.shape, v_exp.shape)
            out[k] = v_old.detach().clone()
    return out, widened, [f"{prefix}.{k}" for k in extra_new]


def _resolve_target_schema(cfg, full46=None):
    """Resolve `(target_d, target_ns, target_ls, target_dur, target_fl, is_full46)`.
    Source `s50/k98/d16` automatically targets Full-46; source `s36/k73/d15` targets Full-46 iff `full46=True`."""
    old_spells = bool(cfg.get("spells_enabled", False))
    if full46 is None:
        use_full46 = old_spells
    else:
        use_full46 = bool(full46)
    if old_spells and not use_full46:
        raise ValueError("source checkpoint is already s50/k98/d16; pass --full46 to upgrade to Full-46 s50/k104/d20/dur21/flags8")
    if use_full46:
        return FULL_D_UNIT, NEW_N_SCALARS, FULL_LV_SLOTS, FULL_DUR_FEAT_DIM, FULL_FLAGS_DIM, True
    return NEW_D_UNIT, NEW_N_SCALARS, NEW_LV_SLOTS, L.DUR_FEAT_DIM, L.FLAGS_DIM_LEGACY, False


def upgrade_models(t0_old, net1_old, t2_old, cfg, seed=20261210, full46=None):
    """Build widened `(t0_new, net1_new, t2_new)` with exact step-0 parity."""
    tgt_d, tgt_ns, tgt_ls, tgt_dur, tgt_fl, is_full46 = _resolve_target_schema(cfg, full46=full46)
    c_trunk = int(net1_old.stem[0].out_channels)
    specs = build_spells_widen_specs(
        c_trunk,
        cfg["hex_planes"],
        old_d_unit=cfg["d_unit"],
        new_d_unit=tgt_d,
        old_n_scalars=cfg.get("n_global_scalars", OLD_N_SCALARS),
        new_n_scalars=tgt_ns,
        old_lv_slots=cfg.get("lv_slots", OLD_LV_SLOTS),
        new_lv_slots=tgt_ls,
        old_flags_dim=cfg.get("flags_dim", L.FLAGS_DIM_LEGACY),
        new_flags_dim=tgt_fl,
        old_dur_feat_dim=cfg.get("dur_feat_dim"),
        new_dur_feat_dim=tgt_dur,
    )
    ch, blocks, heads = L.parse_arch(cfg["arch"])

    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = cfg["norm"], cfg["gpool"], cfg["gpool_se"]
        torch.manual_seed(int(seed))
        t0_new = L.RosterT0Net(d_unit=tgt_d)
        net1_new = L.build_t1_arb(
            cfg["t1_arch"], hex_planes=cfg["hex_planes"], rich_head=cfg["t1_rich_head"], pos_tf=cfg["pos_tf"],
            d_unit=tgt_d, n_global_scalars=tgt_ns, per_side_necro=True, dur_feat_dim=tgt_dur,
        )
        t2_new = L.T2NetArb(
            c_trunk, ch, blocks, lview=True, heads=heads,
            energy_arch=cfg["energy_arch"], vhead_res=cfg["vhead_res"],
            kid_move_gather=cfg["kid_move_gather"], kid_adv=cfg["kid_adv"],
            d_unit=tgt_d, n_global_scalars=tgt_ns, per_side_necro=True, lv_slots=tgt_ls,
            dur_feat_dim=tgt_dur, flags_dim=tgt_fl,
        )
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    t0_sd_new, w0, new_k0 = _copy_and_widen_sd(t0_old.state_dict(), t0_new.state_dict(), "t0", specs)
    n1_sd_new, w1, new_k1 = _copy_and_widen_sd(net1_old.state_dict(), net1_new.state_dict(), "net1", specs)
    t2_sd_new, w2, new_k2 = _copy_and_widen_sd(t2_old.state_dict(), t2_new.state_dict(), "t2", specs)

    t0_new.load_state_dict(t0_sd_new, strict=True)
    net1_new.load_state_dict(n1_sd_new, strict=True)
    t2_new.load_state_dict(t2_sd_new, strict=True)
    t0_new.eval()
    net1_new.eval()
    t2_new.eval()

    widened_all = w0 + w1 + w2
    assert len(widened_all) == len(specs), (len(widened_all), len(specs), widened_all)
    new_keys_all = new_k0 + new_k1 + new_k2
    return t0_new, net1_new, t2_new, specs, widened_all, new_keys_all


def widen_opt_payload(payload, t0_new, net1_new, t2_new, specs):
    """Surgically rebuild AdamW `opt.pt` preserving `step` and moments for all existing params,
    widening all tensors in `specs`, rebuilding `param_groups`/`compat` via `L._build_opt_groups`,
    and verifying `bn_stats_crc` unchanged."""
    if not isinstance(payload, dict) or "compat" not in payload or "state_dict" not in payload:
        raise ValueError("opt.pt missing compat/state_dict keys")
    old_compat = payload["compat"]
    old_sd = payload["state_dict"]
    old_names = old_compat.get("param_names")
    old_shapes = old_compat.get("group_shapes")
    old_groups = old_sd.get("param_groups")
    old_state = old_sd.get("state")
    if not (
        isinstance(old_names, list)
        and isinstance(old_shapes, list)
        and isinstance(old_groups, list)
        and isinstance(old_state, dict)
        and len(old_names) == len(old_shapes) == len(old_groups)
    ):
        raise ValueError("malformed opt.pt compat/state_dict structure")

    old_by_name = {}
    for g_names, g_shapes, g_opt in zip(old_names, old_shapes, old_groups):
        g_pids = g_opt.get("params", [])
        assert len(g_names) == len(g_shapes) == len(g_pids)
        for nm, sh, pid in zip(g_names, g_shapes, g_pids):
            old_by_name[nm] = (pid, list(sh), old_state.get(pid))

    lr = float(old_compat.get("lr", 1e-4))
    wd = float(old_compat.get("wd", 1e-4))
    no_decay_1d = bool(old_compat.get("no_decay_1d", True))
    freeze_trunk = bool(old_compat.get("freeze_trunk", False))
    energy_only = bool(old_compat.get("energy_only", False))

    if energy_only:
        main_named = [(f"t2.ehead.{n}", p) for n, p in t2_new.ehead.named_parameters()]
    elif freeze_trunk:
        main_named = [(f"t2.{n}", p) for n, p in t2_new.named_parameters()]
    else:
        main_named = (
            [(f"t0.{n}", p) for n, p in t0_new.named_parameters()]
            + [(f"t2.{n}", p) for n, p in t2_new.named_parameters()]
            + [(f"net1.{n}", p) for n, p in net1_new.named_parameters()]
        )
    new_opt_groups, new_group_names, new_group_shapes, _ = L._build_opt_groups(
        [("main", main_named, lr)], wd, no_decay_1d
    )
    assert len(new_opt_groups) == len(old_groups), (len(new_opt_groups), len(old_groups))

    new_param_groups = []
    new_state = {}
    widened_opt = []
    next_pid = 0
    for gi, (og, ng_dict, g_names, g_shapes) in enumerate(
        zip(old_groups, new_opt_groups, new_group_names, new_group_shapes)
    ):
        pg = copy.deepcopy(og)
        pg["params"] = []
        pg["lr"] = ng_dict.get("lr", lr)
        if "weight_decay" in ng_dict:
            pg["weight_decay"] = ng_dict["weight_decay"]
        for nm, new_sh in zip(g_names, g_shapes):
            pid = next_pid
            next_pid += 1
            pg["params"].append(pid)
            if nm not in old_by_name:
                assert any(f".{p}" in nm for p in _NEW_SPELL_PREFIXES), f"unexpected new opt param {nm!r}"
                continue
            _old_pid, old_sh, st_old = old_by_name[nm]
            if st_old is None:
                continue
            st_new = {}
            if nm in specs:
                sp = specs[nm]
                assert list(old_sh) != list(new_sh) and old_sh[sp["dim"]] == sp["old_size"] and new_sh[sp["dim"]] == sp["new_size"], (
                    nm, old_sh, new_sh, sp
                )
                for sk, sv in st_old.items():
                    if not torch.is_tensor(sv) or sv.ndim == 0:
                        st_new[sk] = sv.clone() if torch.is_tensor(sv) else copy.deepcopy(sv)
                        continue
                    if sp["kind"] == "multi_insert":
                        if sk == "exp_avg":
                            st_new[sk] = insert_multi_slices(sv, sp["dim"], sp["insertions"], use_seed=False)
                        elif sk in ("exp_avg_sq", "max_exp_avg_sq"):
                            st_new[sk] = insert_multi_slices(sv, sp["dim"], sp["insertions"], use_seed=True)
                        else:
                            raise ValueError(f"unexpected optimizer tensor state key {sk!r} on {nm}")
                    elif sp["kind"] == "kid_rows":
                        if sk == "exp_avg":
                            st_new[sk] = widen_kid_rows(
                                sv, sp["old_slots"], sp["new_slots"], mode="exp_avg",
                                pol_seed_idx=sp["pol_seed_idx"], val_seed_idx=sp["val_seed_idx"],
                            )
                        elif sk in ("exp_avg_sq", "max_exp_avg_sq"):
                            st_new[sk] = widen_kid_rows(
                                sv, sp["old_slots"], sp["new_slots"], mode="exp_avg_sq",
                                pol_seed_idx=sp["pol_seed_idx"], val_seed_idx=sp["val_seed_idx"],
                            )
                        else:
                            raise ValueError(f"unexpected optimizer tensor state key {sk!r} on {nm}")
                    assert list(st_new[sk].shape) == list(new_sh), (nm, sk, st_new[sk].shape, new_sh)
                widened_opt.append((nm, old_sh, new_sh, pid, sp))
            else:
                assert list(old_sh) == list(new_sh), (nm, old_sh, new_sh)
                for sk, sv in st_old.items():
                    st_new[sk] = sv.clone() if torch.is_tensor(sv) else copy.deepcopy(sv)
            new_state[pid] = st_new
        new_param_groups.append(pg)

    new_bn_crc = L._bn_stats_crc(net1_new, t2_new, t0_new)
    if "bn_stats_crc" in old_compat:
        assert int(old_compat["bn_stats_crc"]) == int(new_bn_crc), (
            f"bn_stats_crc changed during surgery: {old_compat['bn_stats_crc']} vs {new_bn_crc}"
        )

    new_compat = copy.deepcopy(old_compat)
    new_compat["param_count"] = sum(len(s) for s in new_group_shapes)
    new_compat["param_names"] = new_group_names
    new_compat["group_shapes"] = new_group_shapes
    new_compat["bn_stats_crc"] = int(new_bn_crc)

    new_payload = {
        "compat": new_compat,
        "state_dict": {
            "state": new_state,
            "param_groups": new_param_groups,
        },
    }
    return new_payload, widened_opt


def _build_verify_batch(rng, batch=8, old_cfg=None, tgt_schema=None):
    """Build a realistic verification batch with BOTH zero and non-zero new inputs for
    `s36/k73/d15 -> s50/k98/d16`, `s36/k73/d15 -> Full-46`, and `s50/k98/d16 -> Full-46`."""
    B = int(batch)
    d_old = OLD_D_UNIT if old_cfg is None else int(old_cfg["d_unit"])
    ns_old = OLD_N_SCALARS if old_cfg is None else int(old_cfg.get("n_global_scalars", OLD_N_SCALARS))
    ls_old = OLD_LV_SLOTS if old_cfg is None else int(old_cfg.get("lv_slots", OLD_LV_SLOTS))
    old_spells = False if old_cfg is None else bool(old_cfg.get("spells_enabled", False))
    d_new, ns_new, ls_new, dur_new, fl_new = (
        (NEW_D_UNIT, NEW_N_SCALARS, NEW_LV_SLOTS, L.DUR_FEAT_DIM, L.FLAGS_DIM_LEGACY)
        if tgt_schema is None
        else tgt_schema
    )

    rs_old = np.zeros((B, L.MAX_ROSTER_SLOTS, d_old + 2), dtype=np.float32)
    rs_new_z = np.zeros((B, L.MAX_ROSTER_SLOTS, d_new + 2), dtype=np.float32)
    rs_new_nz = np.zeros((B, L.MAX_ROSTER_SLOTS, d_new + 2), dtype=np.float32)
    for b in range(B):
        n_occ = int(rng.integers(6, 14))
        occ = rng.choice(L.MAX_ROSTER_SLOTS, size=n_occ, replace=False)
        rs_old[b, occ, 0] = 1.0
        rs_old[b, occ, 1:d_old] = rng.uniform(0.0, 0.8, size=(n_occ, d_old - 1)).astype(np.float32)
        rs_old[b, occ, d_old:] = rng.integers(0, 2, size=(n_occ, 2)).astype(np.float32)
        rs_new_z[b, :, :d_old] = rs_old[b, :, :d_old]
        rs_new_z[b, :, d_new:] = rs_old[b, :, d_old:]
        rs_new_nz[b] = rs_new_z[b]
        rs_new_nz[b, occ, d_old:d_new] = rng.integers(0, 2, size=(n_occ, d_new - d_old)).astype(np.float32)

    rboard = np.zeros((B, SL.CELLS), dtype=np.int32)
    nfinal = np.zeros((B, SL.CELLS), dtype=np.int32)
    nflags_z = np.zeros((B, SL.CELLS), dtype=np.int32)
    for b in range(B):
        rboard[b, 0] = 1
        rboard[b, SL.CELLS - 1] = 27
        occ_c = rng.choice(np.arange(1, SL.CELLS - 1), size=14, replace=False)
        rboard[b, occ_c] = rng.integers(2, 53, size=len(occ_c), dtype=np.int32)
        fin_c = rng.choice(SL.CELLS, size=10, replace=False)
        nfinal[b, fin_c] = rng.integers(1, 27, size=len(fin_c), dtype=np.int32)
        fl_c = rng.choice(SL.CELLS, size=14, replace=False)
        nflags_z[b, fl_c] = rng.integers(1, 64, size=len(fl_c), dtype=np.int32)
    nflags_nz = nflags_z.copy()
    if fl_new == L.FLAGS_DIM_FULL:
        for b in range(B):
            disp_c = rng.choice(SL.CELLS, size=6, replace=False)
            nflags_nz[b, disp_c] |= (rng.integers(1, 4, size=6, dtype=np.int32) << 6)
    rterr = rng.choice([0, 0, 0, 1, 2, 3], size=(B, SL.CELLS)).astype(np.int32)

    rreinf = np.zeros((B, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    nreinf = np.zeros((B, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    for b in range(B):
        for side in (0, 1):
            slots = rng.choice(L.MAX_ROSTER_SLOTS, size=3, replace=False)
            rreinf[b, slots, side] = rng.integers(1, 3, size=3).astype(np.float32)
            slots2 = rng.choice(L.MAX_ROSTER_SLOTS, size=3, replace=False)
            nreinf[b, slots2, side] = rng.integers(1, 3, size=3).astype(np.float32)

    rscal_old = rng.uniform(0.0, 0.8, size=(B, ns_old)).astype(np.float32)
    rscal_old[:, 9:12] = 0.0
    if ns_old >= L.N_GLOBAL_SCALARS_S50:
        rscal_old[:, 46:48] = 0.0
    nscal_old = rng.uniform(0.0, 0.8, size=(B, ns_old)).astype(np.float32)

    rscal_new_z = np.zeros((B, ns_new), dtype=np.float32)
    rscal_new_z[:, :ns_old] = rscal_old
    nscal_new_z = np.zeros((B, ns_new), dtype=np.float32)
    nscal_new_z[:, :ns_old] = nscal_old

    rscal_new_nz = rscal_new_z.copy()
    nscal_new_nz = nscal_new_z.copy()
    if ns_new > ns_old:
        rscal_new_nz[:, ns_old:] = rng.uniform(-0.4, 1.0, size=(B, ns_new - ns_old)).astype(np.float32)
        rscal_new_nz[:, 46:48] = 0.0
        nscal_new_nz[:, ns_old:] = rng.uniform(-0.4, 1.0, size=(B, ns_new - ns_old)).astype(np.float32)

    necro_tbl = L.NECRO_SPECS_SPELLS if old_spells else L.NECRO_SPECS
    necro_names = list(necro_tbl.keys())
    rnecro_old = np.empty((B, 2, d_old), dtype=np.float32)
    rnecro_new_z = np.zeros((B, 2, d_new), dtype=np.float32)
    for b in range(B):
        n0 = necro_names[b % len(necro_names)]
        n1 = necro_names[(b + 3) % len(necro_names)]
        defs = np.array([necro_tbl[n0][0], necro_tbl[n1][0]], dtype=L.UNIT_DEF_DTYPE)
        rnecro_old[b] = L.unit_defs_to_stat_vecs(defs, d_unit=d_old)
        rnecro_new_z[b, :, :d_old] = rnecro_old[b]
    rnecro_new_nz = rnecro_new_z.copy()
    rnecro_new_nz[:, :, d_old:d_new] = rng.integers(0, 2, size=(B, 2, d_new - d_old)).astype(np.float32)

    rspell_old = np.zeros((B, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
    nspell_old = np.zeros((B, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
    rdur_old = np.zeros((B, SL.CELLS, L.DUR_BYTES), dtype=np.uint8)
    ndur_old = np.zeros((B, SL.CELLS, L.DUR_BYTES), dtype=np.uint8)
    if old_spells:
        for b in range(B):
            for s in rng.choice(L.WAVE2_SPELL_IDS, size=3, replace=True):
                rspell_old[b, 0, s] += 1
                nspell_old[b, 0, s] += 1
            rspell_old[b, 1, rng.choice(L.WAVE2_SPELL_IDS, size=2, replace=True)] += 1
            nspell_old[b, 1, rng.choice(L.WAVE2_SPELL_IDS, size=2, replace=True)] += 1
            rspell_old[b, 2, rng.choice(L.WAVE2_SPELL_IDS)] += 1
            nspell_old[b, 2, rng.choice(L.WAVE2_SPELL_IDS)] += 1
            oa, ob = rng.choice(L.WAVE2_SPELL_IDS, size=2, replace=False)
            rspell_old[b, 3, oa] += 1
            rspell_old[b, 3, ob] += 1
            nspell_old[b, 3, oa] += 1
            nspell_old[b, 3, ob] += 1
            # Valid W1/W2 dur bytes: def_shift in 0..15, def_add in 0..255, atk_red in 0..31, flags in 0..255
            dc = rng.choice(SL.CELLS, size=4, replace=False)
            rdur_old[b, dc, 0] = rng.integers(0, 16, size=4, dtype=np.uint8)
            rdur_old[b, dc, 1] = rng.integers(0, 20, size=4, dtype=np.uint8)
            rdur_old[b, dc, 2] = rng.integers(0, 32, size=4, dtype=np.uint8)
            rdur_old[b, dc, 3] = rng.integers(0, 256, size=4, dtype=np.uint8)
            dc2 = rng.choice(SL.CELLS, size=3, replace=False)
            ndur_old[b, dc2, 0] = rng.integers(0, 16, size=3, dtype=np.uint8)
            ndur_old[b, dc2, 1] = rng.integers(0, 20, size=3, dtype=np.uint8)
            ndur_old[b, dc2, 2] = rng.integers(0, 32, size=3, dtype=np.uint8)
            ndur_old[b, dc2, 3] = rng.integers(0, 256, size=3, dtype=np.uint8)

    rspell_z = rspell_old.copy()
    nspell_z = nspell_old.copy()
    rdur_z = rdur_old.copy()
    ndur_z = ndur_old.copy()

    rspell_nz = rspell_old.copy()
    nspell_nz = nspell_old.copy()
    rdur_nz = rdur_old.copy()
    ndur_nz = ndur_old.copy()
    if not old_spells:
        sp_pool = L.FULL_46_SPELL_IDS if ls_new >= L.LV_SLOTS_SPELLS_K104 else L.WAVE1_SPELL_IDS
        for b in range(B):
            for s in rng.choice(sp_pool, size=3, replace=True):
                rspell_nz[b, 0, s] += 1
                nspell_nz[b, 0, s] += 1
            rspell_nz[b, 1, rng.choice(sp_pool, size=2, replace=True)] += 1
            nspell_nz[b, 1, rng.choice(sp_pool, size=2, replace=True)] += 1
            rspell_nz[b, 2, rng.choice(sp_pool)] += 1
            nspell_nz[b, 2, rng.choice(sp_pool)] += 1
            oa, ob = rng.choice(sp_pool, size=2, replace=False)
            rspell_nz[b, 3, oa] += 1
            rspell_nz[b, 3, ob] += 1
            nspell_nz[b, 3, oa] += 1
            nspell_nz[b, 3, ob] += 1
            dc = rng.choice(SL.CELLS, size=4, replace=False)
            rdur_nz[b, dc] = rng.integers(1, 200, size=(4, L.DUR_BYTES), dtype=np.uint8)
            dc2 = rng.choice(SL.CELLS, size=3, replace=False)
            ndur_nz[b, dc2] = rng.integers(1, 200, size=(3, L.DUR_BYTES), dtype=np.uint8)
    elif dur_new == L.DUR_FEAT_DIM_FULL:
        # Inject non-zero W3 terrain+blockade (high nibble of byte 0) & W5 doom/banners (byte 2)
        # while keeping [0..10] channels identical to old W1/W2 dur10 so step-0 identity holds to < 1e-12!
        for b in range(B):
            tc = rng.choice(SL.CELLS, size=5, replace=False)
            rdur_nz[b, tc, 0] |= (rng.integers(1, 10, size=5, dtype=np.uint8) << 4)
            ndur_nz[b, tc[:3], 0] |= (rng.integers(1, 10, size=3, dtype=np.uint8) << 4)
            # Doom on cells with bit 7 == 0 (preserves atk_red in bits 0..4!)
            dc_d = rng.choice(SL.CELLS, size=3, replace=False)
            rdur_nz[b, dc_d, 2] |= (rng.integers(1, 4, size=3, dtype=np.uint8) << 5)
            ndur_nz[b, dc_d[:2], 2] |= (rng.integers(1, 4, size=2, dtype=np.uint8) << 5)
            # W5 friendly banners on cells where old atk_red == 0 (so ch 2 stays 0.0!)
            zero_atk = np.where(rdur_old[b, :, 2] == 0)[0]
            if len(zero_atk) >= 2:
                bc = rng.choice(zero_atk, size=2, replace=False)
                rdur_nz[b, bc, 2] = np.uint8(0x80 | 0x2B)  # taunt + sticky + sc=1 + abs=1
            zero_atk_n = np.where(ndur_old[b, :, 2] == 0)[0]
            if len(zero_atk_n) >= 2:
                bc2 = rng.choice(zero_atk_n, size=2, replace=False)
                ndur_nz[b, bc2, 2] = np.uint8(0x80 | 0x55)  # taunt + undying + sc=2 + abs=2

    probe_cells = (0, SL.N - 1, 13, 14, 27, 30, 37, 44, SL.CELLS - 1)
    kid_old_list, kid_new_exist, kid_new_added = [], [], []
    for row in range(B):
        for ci, cell in enumerate(probe_cells):
            if (row + ci) % 2 == 0:
                for slot in range(ls_old):
                    kid_old_list.append(row * SL.CELLS * ls_old + cell * ls_old + slot)
                    kid_new_exist.append(row * SL.CELLS * ls_new + cell * ls_new + slot)
                for slot in range(ls_old, ls_new):
                    kid_new_added.append(row * SL.CELLS * ls_new + cell * ls_new + slot)
    return {
        "rs_old": rs_old, "rs_new_z": rs_new_z, "rs_new_nz": rs_new_nz,
        "rtbl_old": rs_old[:, :, :d_old].copy(),
        "rtbl_new_z": rs_new_z[:, :, :d_new].copy(),
        "rtbl_new_nz": rs_new_nz[:, :, :d_new].copy(),
        "rnecro_old": rnecro_old, "rnecro_new_z": rnecro_new_z, "rnecro_new_nz": rnecro_new_nz,
        "rboard": rboard, "rterr": rterr, "rreinf": rreinf,
        "rscal_old": rscal_old, "rscal_new_z": rscal_new_z, "rscal_new_nz": rscal_new_nz,
        "nfinal": nfinal, "nflags_z": nflags_z, "nflags_nz": nflags_nz, "nreinf": nreinf,
        "nscal_old": nscal_old, "nscal_new_z": nscal_new_z, "nscal_new_nz": nscal_new_nz,
        "rspell_old": rspell_old, "rspell_z": rspell_z, "rspell_nz": rspell_nz,
        "nspell_old": nspell_old, "nspell_z": nspell_z, "nspell_nz": nspell_nz,
        "rdur_old": rdur_old, "rdur_z": rdur_z, "rdur_nz": rdur_nz,
        "ndur_old": ndur_old, "ndur_z": ndur_z, "ndur_nz": ndur_nz,
        "kid_old": np.array(kid_old_list, dtype=np.int32),
        "kid_new_exist": np.array(kid_new_exist, dtype=np.int32),
        "kid_new_added": np.array(kid_new_added, dtype=np.int32),
        "kid_new_all": np.concatenate([np.array(kid_new_exist, dtype=np.int32), np.array(kid_new_added, dtype=np.int32)]),
    }


def _verify_opt_warm_load(dst_dir, t0_new, net1_new, t2_new, cfg, case):
    """Verify `opt.pt` warm-loads via `L._try_load_opt_init` and executes 1 AdamW step
    with finite non-zero gradients on all widened + brand-new parameters."""
    opt_path = os.path.join(dst_dir, "opt.pt")
    if not os.path.exists(opt_path):
        return {"present": False}

    payload = torch.load(opt_path, map_location="cpu", weights_only=False)
    saved_compat = payload["compat"]
    t0_c = copy.deepcopy(t0_new).train()
    n1_c = copy.deepcopy(net1_new).train()
    t2_c = copy.deepcopy(t2_new).train()
    for m in (t0_c, n1_c, t2_c):
        for mod in m.modules():
            if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                mod.eval()

    lr = float(saved_compat["lr"])
    wd = float(saved_compat["wd"])
    no_decay_1d = bool(saved_compat["no_decay_1d"])
    freeze_trunk = bool(saved_compat["freeze_trunk"])
    energy_only = bool(saved_compat["energy_only"])
    sw = saved_compat.get("stage_weights", [1.0, 1.0, 1.0])
    prn = bool(saved_compat.get("t2_per_record_norm", False))

    if energy_only:
        main_named = [(f"t2.ehead.{n}", p) for n, p in t2_c.ehead.named_parameters()]
    elif freeze_trunk:
        main_named = [(f"t2.{n}", p) for n, p in t2_c.named_parameters()]
    else:
        main_named = (
            [(f"t0.{n}", p) for n, p in t0_c.named_parameters()]
            + [(f"t2.{n}", p) for n, p in t2_c.named_parameters()]
            + [(f"net1.{n}", p) for n, p in n1_c.named_parameters()]
        )
    groups, group_names, group_shapes, _ = L._build_opt_groups([("main", main_named, lr)], wd, no_decay_1d)
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    exp_compat = L._opt_compat_dict(
        group_names, group_shapes, lr, wd, no_decay_1d, prn, sw, freeze_trunk, energy_only,
        L._bn_stats_crc(n1_c, t2_c, t0_c),
    )
    loaded, msg = L._try_load_opt_init(opt, opt_path, exp_compat, "cpu")
    assert loaded, f"opt.pt warm-load FAILED: {msg}"

    B = 4
    d_old = int(cfg["d_unit"])
    d_new = int(t0_c.d_unit)
    ls_new = int(t2_c.lv_slots)
    rs_t = torch.from_numpy(case["rs_new_nz"][:B])
    rn_t = torch.from_numpy(case["rnecro_new_nz"][:B])
    rb_t = torch.from_numpy(case["rboard"][:B])
    rt_t = torch.from_numpy(case["rterr"][:B])
    rr_t = torch.from_numpy(case["rreinf"][:B])
    rsc_t = torch.from_numpy(case["rscal_new_nz"][:B])
    rsp_t = torch.from_numpy(case["rspell_nz"][:B])
    rdr_t = torch.from_numpy(case["rdur_nz"][:B])
    nf_t = torch.from_numpy(case["nfinal"][:B])
    nfl_t = torch.from_numpy(case["nflags_nz"][:B])
    nr_t = torch.from_numpy(case["nreinf"][:B])
    nsc_t = torch.from_numpy(case["nscal_new_nz"][:B])
    nsp_t = torch.from_numpy(case["nspell_nz"][:B])
    ndr_t = torch.from_numpy(case["ndur_nz"][:B])

    opt.zero_grad(set_to_none=True)
    ctx, slot = t0_c(rs_t)
    h, bp, _ = n1_c.forward_trunk_with_base(
        rb_t, rt_t, rsc_t, rr_t, rs_t[:, :, :d_new], ctx, rnecro=rn_t, rspell=rsp_t, rdur=rdr_t
    )
    lg, vl, v2, ex = t2_c(
        h, rb_t, rt_t, rs_t[:, :, :d_new], ctx, slot, nf_t, nfl_t, nr_t, nsc_t,
        rnecro=rn_t, base_p=bp, rdur=rdr_t, ndur=ndr_t, nspell=nsp_t,
    )
    lg3 = lg.reshape(B, SL.CELLS, ls_new)
    vl3 = vl.reshape(B, SL.CELLS, ls_new)
    pick_logits = torch.stack([lg3[:, 27, L.LV_SETTLE_PICK_OFFER_SLOT], lg3[:, 30, L.LV_SETTLE_PICK_OFFER_SLOT]], dim=1)
    dur_logits = torch.stack([lg3[:, 0, L.LV_END_DUR_DONE_SLOT], lg3[:, 0, L.LV_END_DUR_CAT4A_BASE]], dim=1)
    pick_loss = torch.nn.functional.cross_entropy(pick_logits, torch.zeros(B, dtype=torch.long))
    dur_loss = torch.nn.functional.cross_entropy(dur_logits, torch.ones(B, dtype=torch.long))
    extra_cs = (
        torch.nn.functional.cross_entropy(
            torch.stack([lg3[:, 0, L.LV_END_DUR_DONE_SLOT], lg3[:, 5, L.LV_TERRAIN_NORMALIZE_SLOT], lg3[:, 12, L.LV_IMPENDING_DOOM_SLOT]], dim=1),
            torch.ones(B, dtype=torch.long),
        )
        if ls_new >= L.LV_SLOTS_SPELLS_K104
        else 0.0
    )
    loss = (
        pick_loss + dur_loss + extra_cs
        + lg3[:, 0, L.LV_SPAWN_SLOT0_ARB].pow(2).mean()
        + vl3[:, 27, L.LV_SETTLE_PICK_OFFER_SLOT].pow(2).mean()
        + v2.pow(2).mean() + ex.pow(2).mean()
    )
    loss.backward()

    t2_sc_off = n1_c.ch + t2_c.t2_planes
    grad_checks = {
        "t0.in_proj.new_d": float(t0_c.in_proj.weight.grad[:, d_old:d_new].abs().max()),
        "net1.spell_film": float(n1_c.spell_film.weight.grad.abs().max()),
        "net1.rdur_proj": float(n1_c.rdur_proj.weight.grad.abs().max()),
        "t2.inp.nscal50": float(t2_c.inp[0].weight.grad[:, t2_sc_off + 36 : t2_sc_off + 50].abs().max()),
        "t2.rdur_to_inp": float(t2_c.rdur_to_inp.weight.grad.abs().max()),
        "t2.ndur_to_inp": float(t2_c.ndur_to_inp.weight.grad.abs().max()),
        "t2.spell_to_inp": float(t2_c.spell_to_inp.weight.grad.abs().max()),
        "t2.spell_gather.q_pick": float(t2_c.spell_gather.q_pick.weight.grad.abs().max()),
        "t2.spell_gather.q_dur": float(t2_c.spell_gather.q_dur.weight.grad.abs().max()),
        "t2.kid.end_dur": float(t2_c.kid.weight.grad[L.LV_END_DUR_CAT4A_BASE].abs().max()),
        "t2.kid.pick_val": float(t2_c.kid.weight.grad[ls_new + L.LV_SETTLE_PICK_OFFER_SLOT].abs().max()),
    }
    if t2_c.flags_dim == L.FLAGS_DIM_FULL:
        grad_checks["t2.inp.flags8"] = float(t2_c.inp[0].weight.grad[:, t2_sc_off - 2 : t2_sc_off].abs().max())
    if t2_c.dur_feat_dim == L.DUR_FEAT_DIM_FULL:
        grad_checks["net1.rdur_proj.dur21"] = float(n1_c.rdur_proj.weight.grad[:, 10:21].abs().max())
        grad_checks["t2.ndur_to_inp.dur21"] = float(t2_c.ndur_to_inp.weight.grad[:, 10:21].abs().max())
    if ls_new >= L.LV_SLOTS_SPELLS_K104:
        grad_checks["t2.kid.normalize"] = float(t2_c.kid.weight.grad[L.LV_TERRAIN_NORMALIZE_SLOT].abs().max())
        grad_checks["t2.kid.doom"] = float(t2_c.kid.weight.grad[L.LV_IMPENDING_DOOM_SLOT].abs().max())
    for k, gv in grad_checks.items():
        assert math.isfinite(gv) and gv > 0.0, f"expected finite > 0 grad on {k}, got {gv}"

    opt.step()
    for nm, p in main_named:
        assert torch.isfinite(p).all(), f"non-finite param after opt.step(): {nm}"

    return {"present": True, "warm_loaded": True, "param_count": exp_compat["param_count"], "grad_max": grad_checks}


def verify_upgrade(
    t0_old, net1_old, trunk_old, t2_old,
    t0_new, net1_new, trunk_new, t2_new,
    dst_dir, cfg, seed=20261210,
    fp64_tol=1e-10, fp32_tol=1e-6, ort_fp32_tol=1e-5, ort_fp16_tol=2e-3, ort_logit_tol=1e-2,
):
    """Full end-to-end verification of lossless Spell Era surgery:
    1. ZERO forbidden TRT-10 ops + ZERO UINT8 Shape/Slice/Transpose/Gather ops on all 4 ONNX files.
    2. Exact PyTorch FP64 (< 1e-10, target < 1e-12) & FP32 (< 1e-6) parity on BOTH zero and non-zero new inputs.
    3. Exact init checks on newly added slots.
    4. Pure FP32 compact wrapper parity (< 1e-5) + CPU ORT compact ONNX parity.
    5. `opt.pt` warm-load + 1 AdamW step with non-zero gradients on all widened & new params."""
    for fn in ("t0.onnx", "tier1.onnx", "tier2.onnx", "tier2_energy.onnx"):
        fp = os.path.join(dst_dir, fn)
        assert os.path.exists(fp), f"missing exported ONNX: {fp}"
        m = onnx.load(fp)
        ops = {n.op_type for n in m.graph.node}
        for forbidden in REX.FORBIDDEN_TRT10_OPS:
            assert forbidden not in ops, f"{fn} contains forbidden TRT-10 op {forbidden}"
        REX.assert_onnx_no_uint8_shape_ops(fp)

    old_spells = bool(cfg.get("spells_enabled", False))
    ls_old = int(t2_old.lv_slots)
    ls_new = int(t2_new.lv_slots)
    tgt_schema = (
        int(t0_new.d_unit), int(t2_new.n_scalars), ls_new, int(t2_new.dur_feat_dim), int(t2_new.flags_dim)
    )

    rng = np.random.default_rng(seed)
    B = 8
    case = _build_verify_batch(rng, batch=B, old_cfg=cfg, tgt_schema=tgt_schema)
    K_exist = len(case["kid_old"])
    K_all = len(case["kid_new_all"])
    K_pad = 16

    rs_old_t = torch.from_numpy(case["rs_old"])
    rtbl_old_t = torch.from_numpy(case["rtbl_old"])
    rn_old_t = torch.from_numpy(case["rnecro_old"])
    rboard_t = torch.from_numpy(case["rboard"])
    rterr_t = torch.from_numpy(case["rterr"])
    rreinf_t = torch.from_numpy(case["rreinf"])
    rscal_old_t = torch.from_numpy(case["rscal_old"])
    nfinal_t = torch.from_numpy(case["nfinal"])
    nflags_old_t = torch.from_numpy(case["nflags_z"])
    nreinf_t = torch.from_numpy(case["nreinf"])
    nscal_old_t = torch.from_numpy(case["nscal_old"])
    rspell_old_t = torch.from_numpy(case["rspell_old"]) if old_spells else None
    nspell_old_t = torch.from_numpy(case["nspell_old"]) if old_spells else None
    rdur_old_t = torch.from_numpy(case["rdur_old"]) if old_spells else None
    ndur_old_t = torch.from_numpy(case["ndur_old"]) if old_spells else None
    kid_old_t = torch.from_numpy(case["kid_old"])
    kid_new_all_t = torch.from_numpy(case["kid_new_all"])
    hidx_t = torch.arange(B, dtype=torch.int32)

    for mod in (t0_old, net1_old, trunk_old, t2_old, t0_new, net1_new, trunk_new, t2_new):
        mod.eval()

    # 2. Exact PyTorch FP64 parity (both zero AND non-zero new inputs!)
    t0_o64 = copy.deepcopy(t0_old).double().eval()
    n1_o64 = copy.deepcopy(net1_old).double().eval()
    t2_o64 = copy.deepcopy(t2_old).double().eval()
    t0_n64 = copy.deepcopy(t0_new).double().eval()
    n1_n64 = copy.deepcopy(net1_new).double().eval()
    t2_n64 = copy.deepcopy(t2_new).double().eval()
    grp = torch.arange(B, dtype=torch.long)

    with torch.no_grad():
        c_o, s_o = t0_o64(rs_old_t.double())
        h_o, b_o, rs_o = n1_o64.forward_trunk_with_base(
            rboard_t, rterr_t, rscal_old_t.double(), rreinf_t.double(), rtbl_old_t.double(), c_o,
            rnecro=rn_old_t.double(), rspell=rspell_old_t, rdur=rdur_old_t,
        )
        vn_o, vp_o = t2_o64.forward_root_from_base(
            h_o, b_o, rs_o, rscal_old_t.double(), rreinf_t.double(), c_o,
            rspell=rspell_old_t, rdur=rdur_old_t,
        )
        lg_o, vl_o, v2_o, ex_o = t2_o64(
            h_o, rboard_t, rterr_t, rtbl_old_t.double(), c_o, s_o,
            nfinal_t, nflags_old_t, nreinf_t.double(), nscal_old_t.double(),
            rnecro=rn_old_t.double(), rdur=rdur_old_t, ndur=ndur_old_t, nspell=nspell_old_t,
        )
        p_o = t2_o64.expand_planes(rboard_t, rterr_t, rtbl_old_t.double(), nfinal_t, nflags_old_t, rnecro=rn_old_t.double())
        e_o = t2_o64.forward_energy(
            h_o, grp, p_o, nscal_old_t.double(), nreinf_t.double(), rtbl_old_t.double(), c_o,
            rdur_roots=rdur_old_t, nspell=nspell_old_t, ndur=ndur_old_t,
        )
        ef_o = t2_o64.forward_energy_factored(
            h_o, b_o, c_o, rtbl_old_t.double(), grp, nfinal_t, nflags_old_t, nscal_old_t.double(), nreinf_t.double(),
            rnecro_roots=rn_old_t.double(), rdur_roots=rdur_old_t, nspell=nspell_old_t, ndur=ndur_old_t,
        )
        lg_o_3d = lg_o.reshape(B, SL.CELLS, ls_old)
        vl_o_3d = vl_o.reshape(B, SL.CELLS, ls_old)

        fp64_diffs = {}
        new_slot_checks = {}
        for lbl in ("z", "nz"):
            rs_n_t = torch.from_numpy(case[f"rs_new_{lbl}"]).double()
            rtbl_n_t = torch.from_numpy(case[f"rtbl_new_{lbl}"]).double()
            rn_n_t = torch.from_numpy(case[f"rnecro_new_{lbl}"]).double()
            rscal_n_t = torch.from_numpy(case[f"rscal_new_{lbl}"]).double()
            nscal_n_t = torch.from_numpy(case[f"nscal_new_{lbl}"]).double()
            nflags_n_t = torch.from_numpy(case[f"nflags_{lbl}"])
            rspell_t = torch.from_numpy(case[f"rspell_{lbl}"])
            nspell_t = torch.from_numpy(case[f"nspell_{lbl}"])
            rdur_t = torch.from_numpy(case[f"rdur_{lbl}"])
            ndur_t = torch.from_numpy(case[f"ndur_{lbl}"])

            c_n, s_n = t0_n64(rs_n_t)
            h_n, b_n, rs_n = n1_n64.forward_trunk_with_base(
                rboard_t, rterr_t, rscal_n_t, rreinf_t.double(), rtbl_n_t, c_n,
                rnecro=rn_n_t, rspell=rspell_t, rdur=rdur_t,
            )
            vn_n, vp_n = t2_n64.forward_root_from_base(
                h_n, b_n, rs_n, rscal_n_t, rreinf_t.double(), c_n, rspell=rspell_t, rdur=rdur_t
            )
            lg_n, vl_n, v2_n, ex_n = t2_n64(
                h_n, rboard_t, rterr_t, rtbl_n_t, c_n, s_n,
                nfinal_t, nflags_n_t, nreinf_t.double(), nscal_n_t,
                rnecro=rn_n_t, rdur=rdur_t, ndur=ndur_t, nspell=nspell_t,
            )
            p_n = t2_n64.expand_planes(rboard_t, rterr_t, rtbl_n_t, nfinal_t, nflags_n_t, rnecro=rn_n_t)
            e_n = t2_n64.forward_energy(
                h_n, grp, p_n, nscal_n_t, nreinf_t.double(), rtbl_n_t, c_n,
                rdur_roots=rdur_t, nspell=nspell_t, ndur=ndur_t,
            )
            ef_n = t2_n64.forward_energy_factored(
                h_n, b_n, c_n, rtbl_n_t, grp, nfinal_t, nflags_n_t, nscal_n_t, nreinf_t.double(),
                rnecro_roots=rn_n_t, rdur_roots=rdur_t, nspell=nspell_t, ndur=ndur_t,
            )
            lg_n_3d = lg_n.reshape(B, SL.CELLS, ls_new)
            vl_n_3d = vl_n.reshape(B, SL.CELLS, ls_new)
            d_map = {
                "t0_ctx": float((c_n - c_o).abs().max()),
                "t0_slot": float((s_n - s_o).abs().max()),
                "h_trunk": float((h_n - h_o).abs().max()),
                "v_node": float((vn_n - vn_o).abs().max()),
                "v_pos": float((vp_n - vp_o).abs().max()),
                "logit_exist": float((lg_n_3d[:, :, :ls_old] - lg_o_3d).abs().max()),
                "vlog_exist": float((vl_n_3d[:, :, :ls_old] - vl_o_3d).abs().max()),
                "v2": float((v2_n - v2_o).abs().max()),
                "energy": float((ex_n - ex_o).abs().max()),
                "fwd_energy": float((e_n - e_o).abs().max()),
                "fwd_energy_factored": float((ef_n - ef_o).abs().max()),
            }
            for k, v in d_map.items():
                assert v < fp64_tol, f"PyTorch FP64 ({lbl}) parity FAILED on {k}: {v:.3e} >= {fp64_tol:.3e}"
                fp64_diffs[k] = max(fp64_diffs.get(k, 0.0), v)

            if not old_spells:
                # Fresh spell receivers are exact 0.0 -> all new slots have policy == 0.0 and value == TARGET_STAY!
                new_pol_max = float(lg_n_3d[:, :, ls_old:ls_new].abs().max())
                assert new_pol_max == 0.0, f"New slots ({lbl}) policy logits not exact 0.0: {new_pol_max}"
                stay_v = vl_o_3d[:, :, 0]
                stay_v_mean = stay_v.mean(dim=1, keepdim=True).expand_as(stay_v)
                glob_set = set(L.GLOBAL_SPELL_SLOTS)
                max_v_diff = 0.0
                for sl in range(ls_old, ls_new):
                    ref_v = stay_v_mean if sl in glob_set else stay_v
                    max_v_diff = max(max_v_diff, float((vl_n_3d[:, :, sl] - ref_v).abs().max()))
                assert max_v_diff < fp64_tol, f"New slots ({lbl}) value != TARGET_STAY: {max_v_diff}"
                new_slot_checks["policy_logit_max"] = max(new_slot_checks.get("policy_logit_max", 0.0), new_pol_max)
                new_slot_checks["value_vs_stay_max"] = max(new_slot_checks.get("value_vs_stay_max", 0.0), max_v_diff)
            else:
                assert torch.isfinite(lg_n_3d[:, :, ls_old:ls_new]).all()
                assert torch.isfinite(vl_n_3d[:, :, ls_old:ls_new]).all()

    # 3. PyTorch FP32 parity (with non-zero new inputs vs old model, < 1e-6!)
    rs_nz_t = torch.from_numpy(case["rs_new_nz"])
    rtbl_nz_t = torch.from_numpy(case["rtbl_new_nz"])
    rn_nz_t = torch.from_numpy(case["rnecro_new_nz"])
    rscal_nz_t = torch.from_numpy(case["rscal_new_nz"])
    nscal_nz_t = torch.from_numpy(case["nscal_new_nz"])
    nflags_nz_t = torch.from_numpy(case["nflags_nz"])
    rspell_nz_t = torch.from_numpy(case["rspell_nz"])
    nspell_nz_t = torch.from_numpy(case["nspell_nz"])
    rdur_nz_t = torch.from_numpy(case["rdur_nz"])
    ndur_nz_t = torch.from_numpy(case["ndur_nz"])

    with torch.no_grad():
        c_o32, s_o32 = t0_old(rs_old_t)
        c_n32, s_n32 = t0_new(rs_nz_t)
        h_o32, b_o32, rs_o32 = trunk_old.forward_trunk_with_base(
            rboard_t, rterr_t, rscal_old_t, rreinf_t, rtbl_old_t, c_o32,
            rnecro=rn_old_t, rspell=rspell_old_t, rdur=rdur_old_t,
        )
        h_n32, b_n32, rs_n32 = trunk_new.forward_trunk_with_base(
            rboard_t, rterr_t, rscal_nz_t, rreinf_t, rtbl_nz_t, c_n32,
            rnecro=rn_nz_t, rspell=rspell_nz_t, rdur=rdur_nz_t,
        )
        if cfg["t1_trunk"]:
            v1_o32 = torch.sigmoid(net1_old.head(h_o32))
            v1_n32 = torch.sigmoid(net1_new.head(h_n32))
        else:
            vn_o32, vp_o32 = t2_old.forward_root_from_base(
                h_o32, b_o32, rs_o32, rscal_old_t, rreinf_t, c_o32, rspell=rspell_old_t, rdur=rdur_old_t
            )
            vn_n32, vp_n32 = t2_new.forward_root_from_base(
                h_n32, b_n32, rs_n32, rscal_nz_t, rreinf_t, c_n32, rspell=rspell_nz_t, rdur=rdur_nz_t
            )
            v1_o32 = torch.sigmoid(vn_o32 if cfg["t1_node"] else vp_o32)
            v1_n32 = torch.sigmoid(vn_n32 if cfg["t1_node"] else vp_n32)
        orig_t2_old = L.Tier2ExportArb(t2_old).eval()
        orig_t2_new = L.Tier2ExportArb(t2_new).eval()
        lg_o32, vl_o32, v2_o32, en_o32 = orig_t2_old(
            h_o32, hidx_t, rboard_t, rterr_t, rtbl_old_t, c_o32, s_o32,
            nfinal_t, nflags_old_t, nreinf_t, nscal_old_t, kid_old_t, rn_old_t,
            udur=rdur_old_t, nspell=nspell_old_t, ndur=ndur_old_t,
        )
        lg_n32_all, vl_n32_all, v2_n32, en_n32 = orig_t2_new(
            h_n32, hidx_t, rboard_t, rterr_t, rtbl_nz_t, c_n32, s_n32,
            nfinal_t, nflags_nz_t, nreinf_t, nscal_nz_t, kid_new_all_t, rn_nz_t,
            udur=rdur_nz_t, nspell=nspell_nz_t, ndur=ndur_nz_t,
        )
        fp32_refs = {
            "t0_ctx": float(c_o32.abs().max()),
            "t0_slot": float(s_o32.abs().max()),
            "v1": float(v1_o32.abs().max()),
            "logit_exist": float(lg_o32.abs().max()),
            "value_exist": float(vl_o32.abs().max()),
            "v2": float(v2_o32.abs().max()),
            "energy": float(en_o32.abs().max()),
        }
        fp32_diffs = {
            "t0_ctx": float((c_n32 - c_o32).abs().max()),
            "t0_slot": float((s_n32 - s_o32).abs().max()),
            "v1": float((v1_n32 - v1_o32).abs().max()),
            "logit_exist": float((lg_n32_all[:K_exist] - lg_o32).abs().max()),
            "value_exist": float((vl_n32_all[:K_exist] - vl_o32).abs().max()),
            "v2": float((v2_n32 - v2_o32).abs().max()),
            "energy": float((en_n32 - en_o32).abs().max()),
        }
    for k, v in fp32_diffs.items():
        lim = fp32_tol + (1e-6 * fp32_refs[k] if k in ("logit_exist", "energy") else 0.0)
        assert v <= lim, f"PyTorch FP32 parity FAILED on {k}: {v:.3e} > {lim:.3e} (ref_max={fp32_refs[k]:.2f})"

    # 4. CPU ORT parity: exported compact ONNX vs PyTorch FP32 (incl. padded dummy kids!)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]

    sess_t0 = ort.InferenceSession(os.path.join(dst_dir, "t0.onnx"), so, providers=providers)
    sess_t1 = ort.InferenceSession(os.path.join(dst_dir, "tier1.onnx"), so, providers=providers)
    sess_t2 = ort.InferenceSession(os.path.join(dst_dir, "tier2.onnx"), so, providers=providers)
    sess_t2e = ort.InferenceSession(os.path.join(dst_dir, "tier2_energy.onnx"), so, providers=providers)

    hidx_np = np.arange(B, dtype=np.int32)
    k_pack_p = np.concatenate([
        L.pack_arb_compact_kids(case["kid_new_all"], lv_slots=ls_new),
        np.zeros(K_pad, dtype=np.int32),
    ])

    t0c_o, t0s_o, rf48_o, rr48_o, rtbl_p_o, rsfc_o, rstb_o = sess_t0.run(
        None, {"roster_static": case["rs_new_nz"], "rnecro": case["rnecro_new_nz"]}
    )
    v1_o, yh_o = sess_t1.run(
        None,
        {
            "rboard": case["rboard"],
            "rterr": case["rterr"],
            "rscal": case["rscal_new_nz"],
            "rreinf": case["rreinf"],
            "rtbl": case["rtbl_new_nz"],
            "rt0_ctx": t0c_o,
            "rnecro": case["rnecro_new_nz"],
            "rspell": case["rspell_nz"],
            "rdur": case["rdur_nz"],
        },
    )
    ut0_o = L.pack_ut0_tensors(rf48_o, rr48_o, rtbl_p_o, rsfc_o, rstb_o)
    t2_base = {
        "yh_base": yh_o,
        "ut0_pack": ut0_o,
        "hidx": hidx_np,
        "nfinal": case["nfinal"].astype(np.uint8),
        "nflags": case["nflags_nz"].astype(np.uint8),
        "nreinf": case["nreinf"].astype(np.uint8),
        "nscal": case["nscal_new_nz"].astype(np.float16),
        "nspell": case["nspell_nz"],
        "ndur": case["ndur_nz"],
    }
    v2_o, lv_o = sess_t2.run(None, t2_base | {"k_pack": k_pack_p})
    v2e_o, en_o = sess_t2e.run(None, t2_base)
    assert np.all(np.isfinite(lv_o)) and np.all(np.isfinite(v2_o)) and np.all(np.isfinite(en_o))
    assert float(np.max(np.abs(v2e_o - v2_o))) < 1e-5, "ORT tier2_energy v2 != tier2 v2"

    lg_o = lv_o[:K_all, 0].astype(np.float32)
    vl_o = lv_o[:K_all, 1].astype(np.float32)
    ort_fp16_diffs = {
        "t0_ctx": float(np.max(np.abs(t0c_o - c_o32.numpy()))),
        "t0_slot": float(np.max(np.abs(t0s_o - s_o32.numpy()))),
        "v1": float(np.max(np.abs(v1_o - v1_o32.numpy()))),
        "logit_exist": float(np.max(np.abs(lg_o[:K_exist] - lg_o32.numpy()))),
        "value_exist": float(np.max(np.abs(vl_o[:K_exist] - vl_o32.numpy()))),
        "logit_new": float(np.max(np.abs(lg_o[K_exist:] - lg_n32_all[K_exist:].numpy()))),
        "value_new": float(np.max(np.abs(vl_o[K_exist:] - vl_n32_all[K_exist:].numpy()))),
        "v2": float(np.max(np.abs(v2_o - v2_o32.numpy()))),
        "energy": float(np.max(np.abs(en_o - en_o32.numpy()))),
    }
    for k, v in ort_fp16_diffs.items():
        if k in ("t0_ctx", "t0_slot", "v1"):
            lim = ort_fp32_tol
        elif k in ("value_exist", "value_new", "v2"):
            lim = ort_fp16_tol
        else:
            ref_scale = fp32_refs.get(k, 1.0)
            lim = ort_logit_tol + 1e-3 * ref_scale
        assert v < lim, f"ORT CPU compact parity FAILED on {k}: {v:.3e} >= {lim:.3e}"

    # Pure FP32 algebraic check of compact wrappers (zero FP16 truncation -> < 1e-5!)
    f_w = L.fold_t2_arb_weights(t2_new)
    fold_t0_f32 = L.T0ExportFolded(t0_new, t2_new, folded=f_w, fp16_out=False, per_side_necro=True).eval()
    fold_t1_f32 = L.Tier1ExportArbFolded(
        trunk_new, t2_new, use_t2_value=not cfg["t1_trunk"], pos_value=not cfg["t1_node"], folded=f_w, fp16_out=False
    ).eval()
    fold_t2_f32 = L.Tier2ExportArbCompact(t2_new, folded=f_w, fp16_io=False, include_ehead=False).eval()
    fold_t2e_f32 = L.Tier2EnergyExportArbFolded(t2_new, folded=f_w, fp16_io=False).eval()
    with torch.no_grad():
        c32, sl32, rf32, rr32, rt32, sfc32, stb32 = fold_t0_f32(rs_nz_t, rn_nz_t)
        v1_32, yh_32 = fold_t1_f32(
            rboard_t, rterr_t, rscal_nz_t, rreinf_t, rtbl_nz_t, c32, rn_nz_t, rspell_nz_t, rdur_nz_t
        )
        ut0_32 = L.pack_ut0_tensors(rf32, rr32, rt32, sfc32, stb32)
        nf_u8, nfl_u8, nr_u8 = nfinal_t.to(torch.uint8), nflags_nz_t.to(torch.uint8), nreinf_t.to(torch.uint8)
        v2_32, lv_32 = fold_t2_f32(
            yh_32, ut0_32, hidx_t, nf_u8, nfl_u8, nr_u8, nscal_nz_t, nspell_nz_t, ndur_nz_t, torch.from_numpy(k_pack_p)
        )
        v2e_32, en_32 = fold_t2e_f32(
            yh_32, ut0_32, hidx_t, nf_u8, nfl_u8, nr_u8, nscal_nz_t, nspell_nz_t, ndur_nz_t
        )
        assert float((v2e_32 - v2_32).abs().max()) < 1e-6
        compact_fp32_diffs = {
            "t0_ctx": float((c32 - c_o32).abs().max()),
            "v1": float((v1_32 - v1_o32).abs().max()),
            "logit_exist": float((lv_32[:K_exist, 0] - lg_o32).abs().max()),
            "value_exist": float((lv_32[:K_exist, 1] - vl_o32).abs().max()),
            "logit_new": float((lv_32[K_exist:K_all, 0] - lg_n32_all[K_exist:]).abs().max()),
            "value_new": float((lv_32[K_exist:K_all, 1] - vl_n32_all[K_exist:]).abs().max()),
            "v2": float((v2_32 - v2_o32).abs().max()),
            "energy": float((en_32 - en_o32).abs().max()),
        }
    for k, v in compact_fp32_diffs.items():
        lim = ort_fp32_tol + (2e-6 * float(lg_o32.abs().max()) if k in ("logit_exist", "energy") else 0.0)
        assert v < lim, f"Compact FP32 parity FAILED on {k}: {v:.3e} >= {lim:.3e}"

    # 5. opt.pt warm-load + 1 dummy AdamW step + non-zero gradients on widened & new params
    opt_res = _verify_opt_warm_load(dst_dir, t0_new, net1_new, t2_new, cfg, case)

    return {
        "fp64": fp64_diffs,
        "fp32": fp32_diffs,
        "new_slot_init": new_slot_checks,
        "compact_fp32": compact_fp32_diffs,
        "ort_fp16": ort_fp16_diffs,
        "opt": opt_res,
    }


def upgrade_dir(src_dir, dst_dir, overwrite=False, verify=False, seed=20261210, full46=None):
    """Out-of-place CPU-only upgrade from `src_dir` -> `dst_dir`:
      - `s36/k73/d15 -> s50/k98/d16/dur10/flags6` (`full46=False` or `None`)
      - `s36/k73/d15 -> s50/k104/d20/dur21/flags8` (`full46=True`)
      - `s50/k98/d16/dur10/flags6 -> s50/k104/d20/dur21/flags8` (`full46=True` or `None`)."""
    src_abs = os.path.abspath(src_dir)
    dst_abs = os.path.abspath(dst_dir)
    if src_abs == dst_abs:
        raise ValueError("upgrade_to_spells.py is strictly out-of-place: --dst must differ from --src")
    if os.path.exists(dst_abs):
        if not overwrite:
            raise FileExistsError(f"destination already exists: {dst_abs} (pass --overwrite to replace)")
        shutil.rmtree(dst_abs)

    t0_old, net1_old, trunk_old, t2_old, meta, lat, cfg = load_source_checkpoint(src_abs)
    tgt_d, tgt_ns, tgt_ls, tgt_dur, tgt_fl, is_full46 = _resolve_target_schema(cfg, full46=full46)
    t0_new, net1_new, t2_new, specs, widened_all, new_keys_all = upgrade_models(
        t0_old, net1_old, t2_old, cfg, seed=seed, full46=is_full46
    )
    trunk_new = L.TrunkArb(net1_new, update_unused_head_bn=not cfg["t1_trunk"]).eval()

    src_opt = os.path.join(src_abs, "opt.pt")
    new_opt = None
    widened_opt = []
    if os.path.exists(src_opt):
        payload = torch.load(src_opt, map_location="cpu", weights_only=False)
        new_opt, widened_opt = widen_opt_payload(payload, t0_new, net1_new, t2_new, specs)

    parent_dir = os.path.dirname(dst_abs) or "."
    os.makedirs(parent_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix=".upgrade_to_spells_", dir=parent_dir)
    try:
        torch.save(t0_new.state_dict(), os.path.join(tmp_dir, "t0.pt"))
        torch.save(net1_new.state_dict(), os.path.join(tmp_dir, "net.pt"))
        torch.save(t2_new.state_dict(), os.path.join(tmp_dir, "t2.pt"))
        if new_opt is not None:
            torch.save(new_opt, os.path.join(tmp_dir, "opt.pt"))

        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = cfg["norm"], cfg["gpool"], cfg["gpool_se"]
            L.export_onnx_arb(
                t0_new,
                trunk_new,
                t2_new,
                tmp_dir,
                dev="cpu",
                value_prior_tau=cfg["value_prior_tau"],
                t1_node=cfg["t1_node"],
                t1_trunk=cfg["t1_trunk"],
                folded=True,
                compact=True,
                split_ehead=True,
            )
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

        if cfg["prior_temp"] is not None:
            lp = os.path.join(tmp_dir, "lattice.json")
            with open(lp) as f:
                lj = json.load(f)
            lj["prior_temp"] = cfg["prior_temp"]
            with open(lp, "w") as f:
                json.dump(lj, f)

        new_meta = copy.deepcopy(meta)
        new_meta.pop("t1_int8", None)
        new_meta["arb_roster"] = True
        new_meta["n_global_scalars"] = int(tgt_ns)
        new_meta["lv_slots"] = int(tgt_ls)
        new_meta["per_side_necro"] = True
        new_meta["adv_necro_sel"] = True
        new_meta["spells_enabled"] = True
        new_meta["num_spells"] = L.NUM_SPELLS
        new_meta["d_unit"] = int(tgt_d)
        new_meta["d_unit_pad"] = int(L.d_unit_pad_for(tgt_d))
        new_meta["dur_feat_dim"] = int(tgt_dur)
        new_meta["flags_dim"] = int(tgt_fl)
        if cfg.get("spells_enabled"):
            new_meta["upgraded_from_s50_k98"] = os.path.basename(src_abs)
        else:
            new_meta["upgraded_from_s36"] = os.path.basename(src_abs)
        with open(os.path.join(tmp_dir, "meta.json"), "w") as f:
            json.dump(new_meta, f, indent=1)

        verify_res = None
        if verify:
            verify_res = verify_upgrade(
                t0_old, net1_old, trunk_old, t2_old,
                t0_new, net1_new, trunk_new, t2_new,
                tmp_dir, cfg, seed=seed,
            )

        os.replace(tmp_dir, dst_abs)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return {
        "src_dir": src_abs,
        "dst_dir": dst_abs,
        "cfg": cfg,
        "target_schema": {
            "n_global_scalars": int(tgt_ns),
            "lv_slots": int(tgt_ls),
            "d_unit": int(tgt_d),
            "d_unit_pad": int(L.d_unit_pad_for(tgt_d)),
            "dur_feat_dim": int(tgt_dur),
            "flags_dim": int(tgt_fl),
            "full46": bool(is_full46),
        },
        "widened_params": widened_all,
        "new_spell_keys": new_keys_all,
        "widened_opt": widened_opt,
        "verify": verify_res,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Lossless CPU-only Spell Era checkpoint surgery (s36/k73/d15 or s50/k98/d16 -> Full-46 s50/k104/d20/dur21/flags8)"
    )
    ap.add_argument("--src", required=True, help="source s36/k73/d15 or s50/k98/d16 arb24 checkpoint directory (read-only)")
    ap.add_argument("--dst", required=True, help="destination checkpoint directory (must not exist unless --overwrite)")
    ap.add_argument("--full46", action="store_true", help="target Full-46 schema (s50/k104/d20/dur21/flags8); automatic when --src is s50/k98/d16")
    ap.add_argument("--overwrite", action="store_true", help="replace --dst if it already exists")
    ap.add_argument("--verify", action="store_true", help="verify FP64/FP32/compact ORT parity, TRT UINT8 rule, and opt.pt step")
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args()

    res = upgrade_dir(
        args.src, args.dst, overwrite=args.overwrite, verify=args.verify, seed=args.seed,
        full46=True if args.full46 else None,
    )
    ts = res["target_schema"]
    src_tag = (
        f"s{res['cfg']['n_global_scalars']}/k{res['cfg']['lv_slots']}/d{res['cfg']['d_unit']}"
        + (f"/dur{res['cfg']['dur_feat_dim']}" if res["cfg"]["dur_feat_dim"] else "")
        + f"/flags{res['cfg']['flags_dim']}"
    )
    dst_tag = f"s{ts['n_global_scalars']}/k{ts['lv_slots']}/d{ts['d_unit']}/dur{ts['dur_feat_dim']}/flags{ts['flags_dim']}"
    print(f"=== upgrade_to_spells.py: {res['src_dir']} -> {res['dst_dir']} ({src_tag} -> {dst_tag}, spells_enabled=True) ===")
    for name, old_sh, new_sh, detail in res["widened_params"]:
        print(f"  param: {name} {old_sh} -> {new_sh} ({detail})")
    print(f"  new spell tensors: {len(res['new_spell_keys'])} initialized")
    if res["widened_opt"]:
        for name, old_sh, new_sh, _pid, sp in res["widened_opt"]:
            print(f"  opt:   {name} {old_sh} -> {new_sh} (kind={sp['kind']})")
    vr = res["verify"]
    if vr is not None:
        print("  verify FP64 max diff:        ", ", ".join(f"{k}={v:.2e}" for k, v in vr["fp64"].items()))
        print("  verify FP32 max diff:        ", ", ".join(f"{k}={v:.2e}" for k, v in vr["fp32"].items()))
        if vr["new_slot_init"]:
            print("  verify new-slot init:        ", ", ".join(f"{k}={v:.2e}" for k, v in vr["new_slot_init"].items()))
        print("  verify Compact FP32 max diff:", ", ".join(f"{k}={v:.2e}" for k, v in vr["compact_fp32"].items()))
        print("  verify ORT compact max diff: ", ", ".join(f"{k}={v:.2e}" for k, v in vr["ort_fp16"].items()))
        print(f"  verify opt.pt:                warm_loaded={vr['opt'].get('warm_loaded')}, params={vr['opt'].get('param_count')}")


if __name__ == "__main__":
    main()
