#!/usr/bin/env python3
"""Lossless warm-start surgery widening `arb24` checkpoints from `N_GLOBAL_SCALARS = 18` (`per_side_necro = False`)
to `N_GLOBAL_SCALARS = 22` (`per_side_necro = True`), enabling Necromancer Variants with ZERO regression on
Basic-Necro positions!

Strictly CPU-only (forces `CUDA_VISIBLE_DEVICES=""` before importing torch/onnxruntime).
NEVER modifies `--src` in place; refuses existing `--dst` unless `--overwrite` is given.

Widens ONLY the exact 2 parameter tensors (plus AdamW moments in `opt.pt` when present; `t0.pt` is untouched):
  1. `net.pt["stem.0.weight"]` (`net1.stem.0.weight`):
       `[ch, 4*d + 2 + 15 + 1 + H + 48, 3, 3] -> [ch, 4*d + 2 + 19 + 1 + H + 48, 3, 3]`
       (`126+H -> 130+H` at `d=15`): inserts 4 exact `0.0` columns at dim-1 index `2*d + 2 + 15 = 47`,
       right after `rscal[17]` (`opp_gt1`) and right before `reinf_stat`.
  2. `t2.pt["inp.0.weight"]` (`t2.inp.0.weight`):
       `[ch, c_trunk + 3*d + 8 + 18 + 2*d, 1, 1] -> [ch, c_trunk + 3*d + 8 + 22 + 2*d, 1, 1]`
       (`c_trunk + 101 -> c_trunk + 105` at `d=15`): inserts 4 exact `0.0` columns at dim-1 index
       `c_trunk + 3*d + 8 + 18 = c_trunk + 71`, right after `nscal[17]` and right before `reinf_stat`.
  3. `opt.pt` (when present):
       - `exp_avg`: inserts 4 exact `0.0` columns at those exact indices.
       - `exp_avg_sq` (and `max_exp_avg_sq` if present): seeds all 4 new columns from the `[0, 1]`-scaled
         `rscal[13]` (`pts_left_me/3.0`, dim-1 idx `2*d + 2 + 10 = 42` in `net1.stem.0.weight`) /
         `nscal[13]` (dim-1 idx `c_trunk + 3*d + 8 + 13 = c_trunk + 66` in `t2.inp.0.weight`) slice,
         preventing a ~31x step-1 AdamW jump on non-zero `base_income/3.0` (`1.0` / `0.6667`).
       - Preserves `step`, `param_groups`, and verifies `compat.bn_stats_crc` unchanged.

Exports lossless `V3b` folded `t0.onnx`, `tier1.onnx`, `tier2.onnx`, `lattice.json`, and `meta.json`
with `"n_global_scalars": 22` and `"per_side_necro": true`.

Note: Lossless exact parity holds on Basic-Necro positions (`rnecro = [BASIC, BASIC]`,
`sc[18..22] = [1.0, 1.0, 0.0, 0.0]`). Non-basic Necro stat vectors immediately flow through the
existing board-plane weights (intended zero-shot generalization).

Usage:
  CUDA_VISIBLE_DEVICES="" python3 python/upgrade_necro_scalars.py \
      --src data/models/minions/board10/nets/gen600 \
      --dst /tmp/gen600_necro22 \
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

OLD_N_SCALARS = L.N_GLOBAL_SCALARS_S18  # 18
NEW_N_SCALARS = L.N_GLOBAL_SCALARS      # 22
N_ADDED_SCALARS = NEW_N_SCALARS - OLD_N_SCALARS  # 4


def build_scalar_widen_specs(d_unit, c_trunk, hex_planes):
    """Programmatically derive the exact dim-1 insertion plans for the 2 widened parameter tensors
    from `minions_lattice_learner.py`'s encoder layout constants.

    Returns a dict keyed by canonical optimizer parameter name:
      `name -> {"dim": 1, "old_size": int, "new_size": int, "insert_idx": int, "n_add": 4, "seed_idx": int}`
    where `seed_idx` is the dim-1 index of the `[0, 1]`-scaled `rscal[13]` / `nscal[13]` (`pts_left_me/3.0`)
    slice used to seed `exp_avg_sq` on the 4 new columns.
    """
    d = int(d_unit)
    c = int(c_trunk)
    h_p = L.HEX_PLANES_COUNT if hex_planes else 0
    old_pos = L.ARB_POS_SCALARS_S18  # 15
    new_pos = L.ARB_POS_SCALARS      # 19
    assert new_pos - old_pos == N_ADDED_SCALARS == 4

    # 1. PosNetArb.stem.0.weight: [ch, 2*d + 2 + pos_scalars + 2*d + 1 + H + 48, 3, 3]
    #    Layout: my_board(d), opp_board(d), terr(2), sc_pos(old_pos=15: rscal[0..9] + rscal[12..18]),
    #            [INSERT 4: rscal[18..22]], my_reinf_stat(d), opp_reinf_stat(d), ones(1), hex(H), ctx(48)
    #    rscal[13] (`pts_left_me/3.0`) sits at sc_pos[10] -> dim-1 idx = (2*d + 2) + 10 (= 42 at d=15).
    board_ch = 2 * d + 2
    t1_insert_idx = board_ch + old_pos  # 47 at d=15
    t1_seed_idx = board_ch + 10         # 42 at d=15 (rscal[13])
    t1_tail = 2 * d + 1 + h_p + L.T0_CTX_DIM + L.ARB_REINF_ORD_DIM
    t1_old_size = t1_insert_idx + t1_tail
    t1_new_size = t1_old_size + N_ADDED_SCALARS

    # 2. T2NetArb.inp.0.weight: [ch, c_trunk + (3*d + 8) + n_scalars + 2*d, 1, 1]
    #    Layout: h(c_trunk), t2_planes(3*d + 8), nscal(18), [INSERT 4: nscal[18..22]], reinf_stat(2*d)
    #    nscal[13] (`pts_left_me/3.0`) sits at dim-1 idx = c_trunk + (3*d + 8) + 13 (= c_trunk + 66 at d=15).
    t2_planes = 3 * d + 8
    t2_insert_idx = c + t2_planes + OLD_N_SCALARS  # c + 71 at d=15
    t2_seed_idx = c + t2_planes + 13               # c + 66 at d=15 (nscal[13])
    t2_old_size = t2_insert_idx + 2 * d
    t2_new_size = t2_old_size + N_ADDED_SCALARS

    return {
        "net1.stem.0.weight": {
            "dim": 1,
            "old_size": t1_old_size,
            "new_size": t1_new_size,
            "insert_idx": t1_insert_idx,
            "n_add": N_ADDED_SCALARS,
            "seed_idx": t1_seed_idx,
        },
        "t2.inp.0.weight": {
            "dim": 1,
            "old_size": t2_old_size,
            "new_size": t2_new_size,
            "insert_idx": t2_insert_idx,
            "n_add": N_ADDED_SCALARS,
            "seed_idx": t2_seed_idx,
        },
    }


def insert_columns(tensor, dim, insert_idx, n_add, seed_idx=None):
    """Insert `n_add` slices along `dim` at `insert_idx`.
    If `seed_idx is None`, fills the inserted slices with exact `0.0`.
    If `seed_idx is not None`, clones the slice at `seed_idx` and repeats it `n_add` times."""
    dim = int(dim)
    idx = int(insert_idx)
    n_add = int(n_add)
    old_sz = int(tensor.shape[dim])
    assert 0 <= idx <= old_sz, (idx, old_sz)
    new_shape = list(tensor.shape)
    new_shape[dim] = old_sz + n_add
    out = torch.zeros(new_shape, dtype=tensor.dtype, device=tensor.device)

    if idx > 0:
        sl = [slice(None)] * tensor.ndim
        sl[dim] = slice(0, idx)
        out[tuple(sl)] = tensor[tuple(sl)]
    if idx < old_sz:
        sl_old = [slice(None)] * tensor.ndim
        sl_new = [slice(None)] * tensor.ndim
        sl_old[dim] = slice(idx, old_sz)
        sl_new[dim] = slice(idx + n_add, old_sz + n_add)
        out[tuple(sl_new)] = tensor[tuple(sl_old)]
    if seed_idx is not None:
        s_i = int(seed_idx)
        assert 0 <= s_i < old_sz, (s_i, old_sz)
        sl_seed = [slice(None)] * tensor.ndim
        sl_seed[dim] = slice(s_i, s_i + 1)
        seed_slice = tensor[tuple(sl_seed)]
        reps = [1] * tensor.ndim
        reps[dim] = n_add
        sl_ins = [slice(None)] * tensor.ndim
        sl_ins[dim] = slice(idx, idx + n_add)
        out[tuple(sl_ins)] = seed_slice.repeat(*reps)
    return out


def load_s18_checkpoint(src_dir):
    """Load an existing `s18` (`n_global_scalars=18, per_side_necro=False`) `arb24` checkpoint strictly on CPU."""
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
    if not (1 <= d_unit <= L.D_UNIT_PAD):
        raise ValueError(f"invalid inferred d_unit={d_unit} from t0.pt")
    hex_planes = bool(meta.get("hex_planes", False))
    ns, psn = L.infer_arb_scalar_cfg(
        t2_sd=t2_sd, n1_sd=n1_sd, d_unit=d_unit, hex_planes=hex_planes, meta=meta, lat=lat
    )
    if ns != OLD_N_SCALARS or psn:
        raise ValueError(
            f"expected source s18 checkpoint (n_global_scalars={OLD_N_SCALARS}, per_side_necro=False), "
            f"got n_global_scalars={ns}, per_side_necro={psn} in {src_dir}"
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
            d_unit=d_unit, n_global_scalars=OLD_N_SCALARS, per_side_necro=False,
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
            d_unit=d_unit, n_global_scalars=OLD_N_SCALARS, per_side_necro=False,
        )
        t2_old.load_state_dict(t2_sd, strict=True)
        t2_old.eval()
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    return t0_old, net1_old, trunk_old, t2_old, meta, lat, cfg


def _copy_and_widen_sd(old_sd, new_sd, prefix, specs):
    """Strictly copy all state_dict tensors from `old_sd` -> `new_sd`, widening ONLY keys listed
    in `specs` (under `f"{prefix}.{k}"`) and asserting every other tensor matches identically."""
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
            sp = specs[full_name]
            assert int(v_old.shape[sp["dim"]]) == sp["old_size"], (full_name, v_old.shape, sp)
            v_w = insert_columns(v_old, sp["dim"], sp["insert_idx"], sp["n_add"], seed_idx=None)
            if tuple(v_w.shape) != tuple(v_exp.shape):
                raise ValueError(
                    f"widened shape mismatch for {full_name}: got {tuple(v_w.shape)}, expected {tuple(v_exp.shape)}"
                )
            out[k] = v_w
            widened.append((full_name, tuple(v_old.shape), tuple(v_w.shape), sp["insert_idx"]))
        else:
            if tuple(v_old.shape) != tuple(v_exp.shape):
                raise ValueError(
                    f"unexpected shape mismatch on non-widened tensor {full_name}: "
                    f"old={tuple(v_old.shape)} vs new={tuple(v_exp.shape)}"
                )
            out[k] = v_old.clone()
    return out, widened


def upgrade_models(t0_old, net1_old, t2_old, cfg):
    """Losslessly widen `(RosterT0Net, PosNetArb, T2NetArb)` from `s18` -> `s22` (`per_side_necro=True`)."""
    c_trunk = int(net1_old.stem[0].out_channels)
    d_unit = int(cfg["d_unit"])
    specs = build_scalar_widen_specs(d_unit=d_unit, c_trunk=c_trunk, hex_planes=cfg["hex_planes"])

    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = cfg["norm"], cfg["gpool"], cfg["gpool_se"]
        t0_new = L.RosterT0Net(d_unit=d_unit)
        net1_new = L.build_t1_arb(
            cfg["t1_arch"],
            hex_planes=cfg["hex_planes"],
            rich_head=cfg["t1_rich_head"],
            pos_tf=cfg["pos_tf"],
            d_unit=d_unit,
            n_global_scalars=NEW_N_SCALARS,
            per_side_necro=True,
        )
        ch, blocks, heads = L.parse_arch(cfg["arch"])
        t2_new = L.T2NetArb(
            c_trunk, ch, blocks, lview=True, heads=heads,
            energy_arch=cfg["energy_arch"], vhead_res=cfg["vhead_res"],
            kid_move_gather=cfg["kid_move_gather"], kid_adv=cfg["kid_adv"],
            d_unit=d_unit, n_global_scalars=NEW_N_SCALARS, per_side_necro=True,
        )
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    sd0_new, w0 = _copy_and_widen_sd(t0_old.state_dict(), t0_new.state_dict(), "t0", specs)
    sd1_new, w1 = _copy_and_widen_sd(net1_old.state_dict(), net1_new.state_dict(), "net1", specs)
    sd2_new, w2 = _copy_and_widen_sd(t2_old.state_dict(), t2_new.state_dict(), "t2", specs)

    widened_all = w0 + w1 + w2
    if {n for n, _, _, _ in widened_all} != set(specs.keys()):
        raise RuntimeError(
            f"expected exactly 2 widened tensors {sorted(specs.keys())}, got {sorted(n for n, _, _, _ in widened_all)}"
        )

    t0_new.load_state_dict(sd0_new, strict=True)
    net1_new.load_state_dict(sd1_new, strict=True)
    t2_new.load_state_dict(sd2_new, strict=True)
    t0_new.eval()
    net1_new.eval()
    t2_new.eval()
    return t0_new, net1_new, t2_new, specs, widened_all


def widen_opt_payload(payload, t0_new, net1_new, t2_new, specs):
    """Widen `opt.pt` AdamW moments (`exp_avg`, `exp_avg_sq`, `max_exp_avg_sq`) on the exact 2 widened
    tensors: zero-init `exp_avg` on the 4 new columns, and seed `exp_avg_sq` / `max_exp_avg_sq` from
    `[0, 1]`-scaled `rscal[13]` / `nscal[13]`, preserving `step`, `param_groups`, and `bn_stats_crc`."""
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
            raise ValueError(
                f"opt.pt group {gi} length mismatch: names={len(names)}, shapes={len(shapes)}, pids={len(pids)}"
            )
        for pi, (name, sh, pid) in enumerate(zip(names, shapes, pids)):
            pid_to_name[pid] = (name, sh)
            if name not in expected_new_shapes:
                raise ValueError(f"opt.pt contains unknown parameter {name!r}")
            exp_sh = expected_new_shapes[name]
            if name in specs:
                sp = specs[name]
                dim = sp["dim"]
                if sh[dim] != sp["old_size"] or exp_sh[dim] != sp["new_size"]:
                    raise ValueError(
                        f"opt.pt shape mismatch on widened param {name}: saved={sh}, expected_new={exp_sh}"
                    )
                check_sh = list(sh)
                check_sh[dim] = sp["new_size"]
                if check_sh != exp_sh:
                    raise ValueError(f"opt.pt non-widened dims mismatch on {name}: {sh} vs {exp_sh}")
                new_group_shapes[gi][pi] = list(exp_sh)
                widened_opt.append((name, tuple(sh), tuple(exp_sh), pid, sp["insert_idx"], sp["seed_idx"]))
            else:
                if list(sh) != exp_sh:
                    raise ValueError(
                        f"opt.pt unexpected shape mismatch on non-widened param {name}: {sh} vs {exp_sh}"
                    )

    if not compat.get("freeze_trunk", False) and not compat.get("energy_only", False):
        found_names = {w[0] for w in widened_opt}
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
                sp = specs[name]
                if list(sv.shape) != list(old_sh):
                    raise ValueError(f"opt.pt state[{pid}]({name}).{sk} shape {tuple(sv.shape)} != {old_sh}")
                seed_i = None if sk == "exp_avg" else sp["seed_idx"]
                st_new[sk] = insert_columns(sv, sp["dim"], sp["insert_idx"], sp["n_add"], seed_idx=seed_i)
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


def _build_verify_batch(rng, batch=8, d_unit=L.D_UNIT):
    """Build random 24-slot rosters + board states with Basic Necros and non-basic Necro variants."""
    B = int(batch)
    d = int(d_unit)
    rs = np.zeros((B, L.MAX_ROSTER_SLOTS, d + 2), dtype=np.float32)
    for b in range(B):
        n_occ = int(rng.integers(6, 16))
        occ = rng.choice(L.MAX_ROSTER_SLOTS, size=n_occ, replace=False)
        rs[b, occ, 0] = 1.0
        rs[b, occ, 1:d] = rng.uniform(0.0, 0.8, size=(n_occ, d - 1)).astype(np.float32)
        rs[b, occ, d:] = rng.integers(0, 2, size=(n_occ, 2)).astype(np.float32)
    rtbl = rs[:, :, :d].copy()

    rboard = np.zeros((B, SL.CELLS), dtype=np.int32)
    nfinal = np.zeros((B, SL.CELLS), dtype=np.int32)
    nflags = np.zeros((B, SL.CELLS), dtype=np.int32)
    for b in range(B):
        # Always place both Necros on board (code 1 = my necro, code 27 = opp necro) and my necro in nfinal
        rboard[b, 0] = 1
        rboard[b, SL.CELLS - 1] = 27
        occ_c = rng.choice(np.arange(1, SL.CELLS - 1), size=14, replace=False)
        rboard[b, occ_c] = rng.integers(2, 53, size=len(occ_c), dtype=np.int32)
        nfinal[b, 0] = 1
        fin_c = rng.choice(np.arange(1, SL.CELLS), size=10, replace=False)
        nfinal[b, fin_c] = rng.integers(2, 27, size=len(fin_c), dtype=np.int32)
        fl_c = rng.choice(SL.CELLS, size=14, replace=False)
        nflags[b, fl_c] = rng.integers(1, 64, size=len(fl_c), dtype=np.int32)
    rterr = rng.choice([0, 0, 0, 1, 2, 3], size=(B, SL.CELLS)).astype(np.int32)

    rreinf = np.zeros((B, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    nreinf = np.zeros((B, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    for b in range(B):
        for side in (0, 1):
            slots = rng.choice(L.MAX_ROSTER_SLOTS, size=3, replace=False)
            rreinf[b, slots, side] = rng.integers(1, 3, size=3).astype(np.float32)
            slots2 = rng.choice(L.MAX_ROSTER_SLOTS, size=3, replace=False)
            nreinf[b, slots2, side] = rng.integers(1, 3, size=3).astype(np.float32)

    rscal_18 = rng.uniform(0.0, 0.8, size=(B, OLD_N_SCALARS)).astype(np.float32)
    rscal_18[:, 9:12] = 0.0
    nscal_18 = rng.uniform(0.0, 0.8, size=(B, OLD_N_SCALARS)).astype(np.float32)
    # Pad with non-zero Basic Necro defaults [1.0, 1.0, 0.0, 0.0] (also tests zero-column invariance!)
    rscal_22 = L.pad_necro_scalars(rscal_18)
    nscal_22 = L.pad_necro_scalars(nscal_18)

    basic_vec = np.asarray(L.NECRO_STAT_VEC[:d], dtype=np.float32)
    rnecro_basic = np.broadcast_to(basic_vec[None, None, :], (B, 2, d)).copy()

    # Asymmetric non-basic necros (deadly vs flurry, ranged vs mounted, zombie vs arcane, ...)
    alt_pairs = [
        ("deadly", "flurry"),
        ("ranged", "mounted"),
        ("zombie", "arcane"),
        ("flurry", "deadly"),
    ]
    rnecro_alt = np.empty((B, 2, d), dtype=np.float32)
    for b in range(B):
        p0_name, p1_name = alt_pairs[b % len(alt_pairs)]
        defs = np.array([L.NECRO_SPECS[p0_name][0], L.NECRO_SPECS[p1_name][0]], dtype=L.UNIT_DEF_DTYPE)
        rnecro_alt[b] = L.unit_defs_to_stat_vecs(defs, d_unit=d)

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
        "roster_static": rs,
        "rtbl": rtbl,
        "rboard": rboard,
        "rterr": rterr,
        "rreinf": rreinf,
        "rscal_18": rscal_18,
        "nscal_18": nscal_18,
        "rscal_22": rscal_22,
        "nscal_22": nscal_22,
        "rnecro_basic": rnecro_basic,
        "rnecro_alt": rnecro_alt,
        "nfinal": nfinal,
        "nflags": nflags,
        "nreinf": nreinf,
        "kid": kid,
    }


def _verify_opt_warm_load(dst_dir, t0_new, net1_new, t2_new, cfg, batch_data):
    """Verify `opt.pt` warm-loads cleanly via `L._try_load_opt_init` and runs 1 dummy AdamW step."""
    opt_path = os.path.join(dst_dir, "opt.pt")
    if not os.path.exists(opt_path):
        return {"skipped": True}
    payload = torch.load(opt_path, map_location="cpu", weights_only=False)
    compat = payload["compat"]

    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = cfg["norm"], cfg["gpool"], cfg["gpool_se"]
        t0_c = copy.deepcopy(t0_new).train()
        n1_c = copy.deepcopy(net1_new).train()
        t2_c = copy.deepcopy(t2_new).train()
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    freeze_trunk = bool(compat.get("freeze_trunk", False))
    energy_only = bool(compat.get("energy_only", False))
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

    lr = float(compat.get("lr", 1e-3))
    wd = float(compat.get("wd", 1e-4))
    adam_no_decay_1d = bool(compat.get("no_decay_1d", compat.get("adam_no_decay_1d", False)))
    stage_weights = compat.get("stage_weights", compat.get("t2_stage_weights", None))
    groups, group_names, group_shapes, _ = L._build_opt_groups([("main", main_named, lr)], wd, adam_no_decay_1d)
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    cur_compat = L._opt_compat_dict(
        group_names,
        group_shapes,
        lr,
        wd,
        adam_no_decay_1d,
        bool(compat.get("t2_per_record_norm", False)),
        stage_weights,
        freeze_trunk,
        energy_only,
        L._bn_stats_crc(n1_c, t2_c, t0_c),
    )
    ok, msg = L._try_load_opt_init(opt, opt_path, cur_compat, dev="cpu")
    if not ok:
        raise RuntimeError(f"opt.pt warm-load FAILED: {msg}")

    # Run 1 dummy forward + backward + AdamW step
    b = 2
    rs_t = torch.from_numpy(batch_data["roster_static"][:b])
    rtbl_t = torch.from_numpy(batch_data["rtbl"][:b])
    rb_t = torch.from_numpy(batch_data["rboard"][:b])
    rt_t = torch.from_numpy(batch_data["rterr"][:b])
    rr_t = torch.from_numpy(batch_data["rreinf"][:b])
    rscal_t = torch.from_numpy(batch_data["rscal_22"][:b])
    nfin_t = torch.from_numpy(batch_data["nfinal"][:b])
    nflg_t = torch.from_numpy(batch_data["nflags"][:b])
    nreinf_t = torch.from_numpy(batch_data["nreinf"][:b])
    nscal_t = torch.from_numpy(batch_data["nscal_22"][:b])
    rn_t = torch.from_numpy(batch_data["rnecro_alt"][:b])

    opt.zero_grad(set_to_none=True)
    ctx, slot = t0_c(rs_t)
    h, b28, rstat = n1_c.forward_trunk_with_base(rb_t, rt_t, rscal_t, rr_t, rtbl_t, ctx, rnecro=rn_t)
    v_n, v_p = t2_c.forward_root_from_base(h, b28, rstat, rscal_t, rr_t, ctx)
    lg, vl, v2, ex = t2_c(h, rb_t, rt_t, rtbl_t, ctx, slot, nfin_t, nflg_t, nreinf_t, nscal_t, rnecro=rn_t)
    loss = v_n.mean() + v_p.mean() + lg.mean() + vl.mean() + v2.mean() + ex.mean()
    loss.backward()
    opt.step()

    for m_name, mod in (("t0", t0_c), ("net1", n1_c), ("t2", t2_c)):
        for p_name, p in mod.named_parameters():
            if not torch.isfinite(p).all():
                raise RuntimeError(f"non-finite param after 1 dummy AdamW step: {m_name}.{p_name}")
    return {"skipped": False, "warm_loaded": True, "msg": msg}


def verify_upgrade(
    t0_old,
    net1_old,
    trunk_old,
    t2_old,
    t0_new,
    net1_new,
    trunk_new,
    t2_new,
    dst_dir,
    cfg,
    batch=8,
    seed=20261209,
    fp64_tol=1e-12,
    fp32_tol=1e-5,
    ort_fp16_tol=1e-3,
    ort_logit_tol=3e-3,
):
    """Comprehensive verification suite for `s18 -> s22` lossless surgery."""
    # 1. ONNX ops & exact input signatures
    expected_inputs = {
        "t0.onnx": ["roster_static", "rnecro"],
        "tier1.onnx": ["rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx", "rnecro"],
        "tier2.onnx": [
            "yh_base", "ufinal48", "ureinf48", "utbl16", "uslot_fc", "ustat_b",
            "hidx", "nfinal", "nflags", "nreinf", "nscal",
            "k_slot", "k_src", "k_dst", "k_mv_scale", "k_sp_idx", "k_sp_mask",
        ],
    }
    for fn, exp_in in expected_inputs.items():
        m = onnx.load(os.path.join(dst_dir, fn))
        ops = {n.op_type for n in m.graph.node}
        for forbidden in FORBIDDEN_TRT10_OPS:
            assert forbidden not in ops, f"{fn} contains forbidden TRT-10 op {forbidden}"
        got_in = [i.name for i in m.graph.input]
        assert got_in == exp_in, f"{fn} input names mismatch: got={got_in}, expected={exp_in}"

    rng = np.random.default_rng(seed)
    case = _build_verify_batch(rng, batch=batch, d_unit=cfg["d_unit"])
    B = batch
    K_real = len(case["kid"])

    rs_t = torch.from_numpy(case["roster_static"])
    rtbl_t = torch.from_numpy(case["rtbl"])
    rboard_t = torch.from_numpy(case["rboard"])
    rterr_t = torch.from_numpy(case["rterr"])
    rreinf_t = torch.from_numpy(case["rreinf"])
    rscal18_t = torch.from_numpy(case["rscal_18"])
    nscal18_t = torch.from_numpy(case["nscal_18"])
    rscal22_t = torch.from_numpy(case["rscal_22"])
    nscal22_t = torch.from_numpy(case["nscal_22"])
    rn_basic_t = torch.from_numpy(case["rnecro_basic"])
    rn_alt_t = torch.from_numpy(case["rnecro_alt"])
    nfinal_t = torch.from_numpy(case["nfinal"])
    nflags_t = torch.from_numpy(case["nflags"])
    nreinf_t = torch.from_numpy(case["nreinf"])
    kid_t = torch.from_numpy(case["kid"])
    hidx_t = torch.arange(B, dtype=torch.int32)

    t0_old.eval()
    net1_old.eval()
    trunk_old.eval()
    t2_old.eval()
    t0_new.eval()
    net1_new.eval()
    trunk_new.eval()
    t2_new.eval()

    # 2. Exact PyTorch FP64 parity on Basic-Necro positions (should be < 1e-12!)
    t0_o64 = copy.deepcopy(t0_old).double().eval()
    n1_o64 = copy.deepcopy(net1_old).double().eval()
    t2_o64 = copy.deepcopy(t2_old).double().eval()
    t0_n64 = copy.deepcopy(t0_new).double().eval()
    n1_n64 = copy.deepcopy(net1_new).double().eval()
    t2_n64 = copy.deepcopy(t2_new).double().eval()
    with torch.no_grad():
        c_o, s_o = t0_o64(rs_t.double())
        c_n, s_n = t0_n64(rs_t.double())
        h_o, b_o, rs_o = n1_o64.forward_trunk_with_base(
            rboard_t, rterr_t, rscal18_t.double(), rreinf_t.double(), rtbl_t.double(), c_o
        )
        h_n, b_n, rs_n = n1_n64.forward_trunk_with_base(
            rboard_t, rterr_t, rscal22_t.double(), rreinf_t.double(), rtbl_t.double(), c_n, rnecro=rn_basic_t.double()
        )
        vn_o, vp_o = t2_o64.forward_root_from_base(h_o, b_o, rs_o, rscal18_t.double(), rreinf_t.double(), c_o)
        vn_n, vp_n = t2_n64.forward_root_from_base(h_n, b_n, rs_n, rscal22_t.double(), rreinf_t.double(), c_n)
        lg_o, vl_o, v2_o, ex_o = t2_o64(
            h_o, rboard_t, rterr_t, rtbl_t.double(), c_o, s_o,
            nfinal_t, nflags_t, nreinf_t.double(), nscal18_t.double(),
        )
        lg_n, vl_n, v2_n, ex_n = t2_n64(
            h_n, rboard_t, rterr_t, rtbl_t.double(), c_n, s_n,
            nfinal_t, nflags_t, nreinf_t.double(), nscal22_t.double(), rnecro=rn_basic_t.double(),
        )
        p_o = t2_o64.expand_planes(rboard_t, rterr_t, rtbl_t.double(), nfinal_t, nflags_t)
        p_n = t2_n64.expand_planes(rboard_t, rterr_t, rtbl_t.double(), nfinal_t, nflags_t, rnecro=rn_basic_t.double())
        grp = torch.arange(B, dtype=torch.long)
        e_o = t2_o64.forward_energy(h_o, grp, p_o, nscal18_t.double(), nreinf_t.double(), rtbl_t.double(), c_o)
        e_n = t2_n64.forward_energy(h_n, grp, p_n, nscal22_t.double(), nreinf_t.double(), rtbl_t.double(), c_n)

        fp64_diffs = {
            "t0_ctx": float((c_n - c_o).abs().max()),
            "t0_slot": float((s_n - s_o).abs().max()),
            "h_trunk": float((h_n - h_o).abs().max()),
            "v_node": float((vn_n - vn_o).abs().max()),
            "v_pos": float((vp_n - vp_o).abs().max()),
            "logit": float((lg_n - lg_o).abs().max()),
            "vlog": float((vl_n - vl_o).abs().max()),
            "v2": float((v2_n - v2_o).abs().max()),
            "energy": float((ex_n - ex_o).abs().max()),
            "fwd_energy": float((e_n - e_o).abs().max()),
        }
    for k, v in fp64_diffs.items():
        assert v < fp64_tol, f"PyTorch FP64 parity FAILED on {k}: {v:.3e} >= {fp64_tol:.3e}"

    # 3. PyTorch FP32 parity (s22 vs s18)
    with torch.no_grad():
        c_o32, s_o32 = t0_old(rs_t)
        c_n32, s_n32 = t0_new(rs_t)
        h_o32, b_o32, rs_o32 = trunk_old.forward_trunk_with_base(
            rboard_t, rterr_t, rscal18_t, rreinf_t, rtbl_t, c_o32
        )
        h_n32, b_n32, rs_n32 = trunk_new.forward_trunk_with_base(
            rboard_t, rterr_t, rscal22_t, rreinf_t, rtbl_t, c_n32, rnecro=rn_basic_t
        )
        if cfg["t1_trunk"]:
            v1_o32 = torch.sigmoid(net1_old.head(h_o32))
            v1_n32 = torch.sigmoid(net1_new.head(h_n32))
        else:
            vn_o32, vp_o32 = t2_old.forward_root_from_base(h_o32, b_o32, rs_o32, rscal18_t, rreinf_t, c_o32)
            vn_n32, vp_n32 = t2_new.forward_root_from_base(h_n32, b_n32, rs_n32, rscal22_t, rreinf_t, c_n32)
            v1_o32 = torch.sigmoid(vn_o32 if cfg["t1_node"] else vp_o32)
            v1_n32 = torch.sigmoid(vn_n32 if cfg["t1_node"] else vp_n32)
        orig_t2_old = L.Tier2ExportArb(t2_old).eval()
        orig_t2_new = L.Tier2ExportArb(t2_new).eval()
        lg_o32, vl_o32, v2_o32, en_o32 = orig_t2_old(
            h_o32, hidx_t, rboard_t, rterr_t, rtbl_t, c_o32, s_o32, nfinal_t, nflags_t, nreinf_t, nscal18_t, kid_t
        )
        lg_n32, vl_n32, v2_n32, en_n32 = orig_t2_new(
            h_n32, hidx_t, rboard_t, rterr_t, rtbl_t, c_n32, s_n32,
            nfinal_t, nflags_t, nreinf_t, nscal22_t, kid_t, rn_basic_t,
        )
        fp32_diffs = {
            "t0_ctx": float((c_n32 - c_o32).abs().max()),
            "t0_slot": float((s_n32 - s_o32).abs().max()),
            "v1": float((v1_n32 - v1_o32).abs().max()),
            "logit": float((lg_n32 - lg_o32).abs().max()),
            "value": float((vl_n32 - vl_o32).abs().max()),
            "v2": float((v2_n32 - v2_o32).abs().max()),
            "energy": float((en_n32 - en_o32).abs().max()),
        }
    for k, v in fp32_diffs.items():
        assert v < fp32_tol, f"PyTorch FP32 parity FAILED on {k}: {v:.3e} >= {fp32_tol:.3e}"

    # 4. CPU ORT parity: exported s22 folded ONNX vs PyTorch FP32 & vs s18 unfolded ONNX
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]

    sess_t0 = ort.InferenceSession(os.path.join(dst_dir, "t0.onnx"), so, providers=providers)
    sess_t1 = ort.InferenceSession(os.path.join(dst_dir, "tier1.onnx"), so, providers=providers)
    sess_t2 = ort.InferenceSession(os.path.join(dst_dir, "tier2.onnx"), so, providers=providers)

    k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask = L.pack_arb_sparse_kids(case["kid"])
    hidx_np = np.arange(B, dtype=np.int32)

    t0c_o, t0s_o, rf48_o, rr48_o, rtbl16_o, rsfc_o, rstb_o = sess_t0.run(
        None, {"roster_static": case["roster_static"], "rnecro": case["rnecro_basic"]}
    )
    v1_o, yh_o = sess_t1.run(
        None,
        {
            "rboard": case["rboard"],
            "rterr": case["rterr"],
            "rscal": case["rscal_22"],
            "rreinf": case["rreinf"],
            "rtbl": case["rtbl"],
            "rt0_ctx": t0c_o,
            "rnecro": case["rnecro_basic"],
        },
    )
    lg_o, vl_o, v2_o, en_o = sess_t2.run(
        None,
        {
            "yh_base": yh_o,
            "ufinal48": rf48_o,
            "ureinf48": rr48_o,
            "utbl16": rtbl16_o,
            "uslot_fc": rsfc_o,
            "ustat_b": rstb_o,
            "hidx": hidx_np,
            "nfinal": case["nfinal"],
            "nflags": case["nflags"],
            "nreinf": case["nreinf"],
            "nscal": case["nscal_22"],
            "k_slot": k_slot,
            "k_src": k_src,
            "k_dst": k_dst,
            "k_mv_scale": k_mv_scale,
            "k_sp_idx": k_sp_idx,
            "k_sp_mask": k_sp_mask,
        },
    )

    ort_fp16_diffs = {
        "t0_ctx": float(np.max(np.abs(t0c_o - c_o32.numpy()))),
        "t0_slot": float(np.max(np.abs(t0s_o - s_o32.numpy()))),
        "v1": float(np.max(np.abs(v1_o - v1_o32.numpy()))),
        "logit": float(np.max(np.abs(lg_o - lg_o32.numpy()))),
        "value": float(np.max(np.abs(vl_o - vl_o32.numpy()))),
        "v2": float(np.max(np.abs(v2_o - v2_o32.numpy()))),
        "energy": float(np.max(np.abs(en_o - en_o32.numpy()))),
    }
    for k, v in ort_fp16_diffs.items():
        lim = fp32_tol if k in ("t0_ctx", "t0_slot", "v1") else (ort_fp16_tol if k in ("value", "v2") else ort_logit_tol)
        assert v < lim, f"ORT CPU FP16-folded parity FAILED on {k}: {v:.3e} >= {lim:.3e}"

    # Pure FP32 CPU ORT check (export folded with fp16_out=False into tempdir -> < 1e-5!)
    with tempfile.TemporaryDirectory() as td_f32:
        f_w = L.fold_t2_arb_weights(t2_new)
        t0_f32_path = os.path.join(td_f32, "t0_f32.onnx")
        t1_f32_path = os.path.join(td_f32, "t1_f32.onnx")
        torch.onnx.export(
            L.T0ExportFolded(t0_new, t2_new, folded=f_w, fp16_out=False, per_side_necro=True).eval(),
            (
                torch.zeros(2, L.MAX_ROSTER_SLOTS, cfg["d_unit"] + 2, dtype=torch.float32),
                torch.zeros(2, 2, cfg["d_unit"], dtype=torch.float32),
            ),
            t0_f32_path,
            input_names=["roster_static", "rnecro"],
            output_names=["t0_ctx", "t0_slot", "r_final48", "r_reinf48", "r_tbl16", "r_slot_fc", "r_stat_b"],
            dynamic_axes={n: {0: "b"} for n in ("roster_static", "rnecro", "t0_ctx", "t0_slot", "r_final48", "r_reinf48", "r_tbl16", "r_slot_fc", "r_stat_b")},
            opset_version=17,
            dynamo=False,
        )
        torch.onnx.export(
            L.Tier1ExportArbFolded(
                trunk_new, t2_new, use_t2_value=not cfg["t1_trunk"], pos_value=not cfg["t1_node"], folded=f_w, fp16_out=False
            ).eval(),
            (
                torch.zeros(2, SL.CELLS, dtype=torch.int32),
                torch.zeros(2, SL.CELLS, dtype=torch.int32),
                torch.zeros(2, NEW_N_SCALARS, dtype=torch.float32),
                torch.zeros(2, L.MAX_ROSTER_SLOTS, 2, dtype=torch.float32),
                torch.zeros(2, L.MAX_ROSTER_SLOTS, cfg["d_unit"], dtype=torch.float32),
                torch.zeros(2, L.T0_CTX_DIM, dtype=torch.float32),
                torch.zeros(2, 2, cfg["d_unit"], dtype=torch.float32),
            ),
            t1_f32_path,
            input_names=["rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx", "rnecro"],
            output_names=["v1", "h"],
            dynamic_axes={n: {0: "b"} for n in ("rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx", "rnecro", "v1", "h")},
            opset_version=17,
            dynamo=False,
        )
        s0_32 = ort.InferenceSession(t0_f32_path, so, providers=providers)
        s1_32 = ort.InferenceSession(t1_f32_path, so, providers=providers)
        c32, sl32, rf32, rr32, rt32, sfc32, stb32 = s0_32.run(
            None, {"roster_static": case["roster_static"], "rnecro": case["rnecro_basic"]}
        )
        v1_32, yh_32 = s1_32.run(
            None,
            {
                "rboard": case["rboard"],
                "rterr": case["rterr"],
                "rscal": case["rscal_22"],
                "rreinf": case["rreinf"],
                "rtbl": case["rtbl"],
                "rt0_ctx": c32,
                "rnecro": case["rnecro_basic"],
            },
        )
        fold_t2_pt = L.Tier2ExportArbFolded(t2_new, folded=f_w).eval()
        with torch.no_grad():
            lg_f32, vl_f32, v2_f32, en_f32 = fold_t2_pt(
                torch.from_numpy(yh_32),
                torch.from_numpy(rf32),
                torch.from_numpy(rr32),
                torch.from_numpy(rt32),
                torch.from_numpy(sfc32),
                torch.from_numpy(stb32),
                hidx_t, nfinal_t, nflags_t, nreinf_t, nscal22_t,
                torch.from_numpy(k_slot),
                torch.from_numpy(k_src),
                torch.from_numpy(k_dst),
                torch.from_numpy(k_mv_scale),
                torch.from_numpy(k_sp_idx),
                torch.from_numpy(k_sp_mask),
            )
        ort_fp32_diffs = {
            "t0_ctx": float(np.max(np.abs(c32 - c_o32.numpy()))),
            "v1": float(np.max(np.abs(v1_32 - v1_o32.numpy()))),
            "logit": float((lg_f32 - lg_o32).abs().max()),
            "value": float((vl_f32 - vl_o32).abs().max()),
            "v2": float((v2_f32 - v2_o32).abs().max()),
            "energy": float((en_f32 - en_o32).abs().max()),
        }
    for k, v in ort_fp32_diffs.items():
        lim = fp32_tol + (2e-6 * float(lg_o32.abs().max()) if k in ("logit", "energy") else 0.0)
        assert v < lim, f"ORT CPU FP32 parity FAILED on {k}: {v:.3e} >= {lim:.3e}"

    # 5. Non-basic Necro sensitivity check (rnecro_alt vs rnecro_basic)
    t0c_a, t0s_a, rf48_a, rr48_a, rtbl16_a, rsfc_a, rstb_a = sess_t0.run(
        None, {"roster_static": case["roster_static"], "rnecro": case["rnecro_alt"]}
    )
    assert np.max(np.abs(t0c_a - t0c_o)) == 0.0, "T0 ctx should depend only on 24 roster slots"
    assert np.max(np.abs(rf48_a[:, 0, :].astype(np.float32) - rf48_o[:, 0, :].astype(np.float32))) == 0.0
    assert np.max(np.abs(rf48_a[:, 2:, :].astype(np.float32) - rf48_o[:, 2:, :].astype(np.float32))) == 0.0
    rf48_necro_delta = float(np.max(np.abs(rf48_a[:, 1, :].astype(np.float32) - rf48_o[:, 1, :].astype(np.float32))))
    assert rf48_necro_delta > 0.0, "t0.onnx r_final48[:, 1, :] did not change for non-basic Necro!"

    v1_a, yh_a = sess_t1.run(
        None,
        {
            "rboard": case["rboard"],
            "rterr": case["rterr"],
            "rscal": case["rscal_22"],
            "rreinf": case["rreinf"],
            "rtbl": case["rtbl"],
            "rt0_ctx": t0c_a,
            "rnecro": case["rnecro_alt"],
        },
    )
    lg_a, vl_a, v2_a, en_a = sess_t2.run(
        None,
        {
            "yh_base": yh_a,
            "ufinal48": rf48_a,
            "ureinf48": rr48_a,
            "utbl16": rtbl16_a,
            "uslot_fc": rsfc_a,
            "ustat_b": rstb_a,
            "hidx": hidx_np,
            "nfinal": case["nfinal"],
            "nflags": case["nflags"],
            "nreinf": case["nreinf"],
            "nscal": case["nscal_22"],
            "k_slot": k_slot,
            "k_src": k_src,
            "k_dst": k_dst,
            "k_mv_scale": k_mv_scale,
            "k_sp_idx": k_sp_idx,
            "k_sp_mask": k_sp_mask,
        },
    )
    assert all(np.all(np.isfinite(x)) for x in (v1_a, yh_a, lg_a, vl_a, v2_a, en_a)), "non-finite non-basic output"
    nonbasic_deltas = {
        "r_final48_necro": rf48_necro_delta,
        "v1": float(np.max(np.abs(v1_a - v1_o))),
        "yh_base": float(np.max(np.abs(yh_a.astype(np.float32) - yh_o.astype(np.float32)))),
        "logit": float(np.max(np.abs(lg_a[:K_real] - lg_o[:K_real]))),
        "v2": float(np.max(np.abs(v2_a - v2_o))),
        "energy": float(np.max(np.abs(en_a - en_o))),
    }
    assert nonbasic_deltas["yh_base"] > 0.0 and nonbasic_deltas["logit"] > 0.0, (
        f"non-basic Necro produced zero delta: {nonbasic_deltas}"
    )

    # 6. opt.pt warm-load + 1 dummy AdamW step
    opt_res = _verify_opt_warm_load(dst_dir, t0_new, net1_new, t2_new, cfg, case)

    return {
        "fp64": fp64_diffs,
        "fp32": fp32_diffs,
        "ort_fp32": ort_fp32_diffs,
        "ort_fp16": ort_fp16_diffs,
        "nonbasic_deltas": nonbasic_deltas,
        "opt": opt_res,
    }


def upgrade_dir(src_dir, dst_dir, overwrite=False, verify=False, seed=20261209):
    """Out-of-place CPU-only `s18 -> s22` upgrade from `src_dir` -> `dst_dir`."""
    src_abs = os.path.abspath(src_dir)
    dst_abs = os.path.abspath(dst_dir)
    if src_abs == dst_abs:
        raise ValueError("upgrade_necro_scalars.py is strictly out-of-place: --dst must differ from --src")
    if os.path.exists(dst_abs):
        if not overwrite:
            raise FileExistsError(f"destination already exists: {dst_abs} (pass --overwrite to replace)")
        shutil.rmtree(dst_abs)

    t0_old, net1_old, trunk_old, t2_old, meta, lat, cfg = load_s18_checkpoint(src_abs)
    t0_new, net1_new, t2_new, specs, widened_all = upgrade_models(t0_old, net1_old, t2_old, cfg)
    trunk_new = L.TrunkArb(net1_new, update_unused_head_bn=not cfg["t1_trunk"]).eval()

    src_opt = os.path.join(src_abs, "opt.pt")
    new_opt = None
    widened_opt = []
    if os.path.exists(src_opt):
        payload = torch.load(src_opt, map_location="cpu", weights_only=False)
        new_opt, widened_opt = widen_opt_payload(payload, t0_new, net1_new, t2_new, specs)

    parent_dir = os.path.dirname(dst_abs) or "."
    os.makedirs(parent_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix=".upgrade_necro_", dir=parent_dir)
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
                compact=False,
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
        new_meta["n_global_scalars"] = NEW_N_SCALARS
        new_meta["per_side_necro"] = True
        new_meta["d_unit"] = int(cfg["d_unit"])
        new_meta["upgraded_from_s18"] = os.path.basename(src_abs)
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
        "widened_params": widened_all,
        "widened_opt": widened_opt,
        "verify": verify_res,
    }


def main():
    ap = argparse.ArgumentParser(description="Lossless CPU-only s18 -> s22 (Necromancer Variants) checkpoint upgrade")
    ap.add_argument("--src", required=True, help="source s18 arb24 checkpoint directory (read-only)")
    ap.add_argument("--dst", required=True, help="destination s22 checkpoint directory (must not exist unless --overwrite)")
    ap.add_argument("--overwrite", action="store_true", help="replace --dst if it already exists")
    ap.add_argument("--verify", action="store_true", help="verify FP64/FP32/ORT parity, non-basic sensitivity, and opt.pt step")
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    res = upgrade_dir(args.src, args.dst, overwrite=args.overwrite, verify=args.verify, seed=args.seed)
    print(f"=== upgrade_necro_scalars.py: {res['src_dir']} -> {res['dst_dir']} (s18 -> s22, per_side_necro=True) ===")
    for name, old_sh, new_sh, ins in res["widened_params"]:
        print(f"  param: {name} {old_sh} -> {new_sh} (+4 zero cols at dim-1 idx {ins})")
    if res["widened_opt"]:
        for name, old_sh, new_sh, _pid, ins, seed_i in res["widened_opt"]:
            print(f"  opt:   {name} {old_sh} -> {new_sh} (exp_avg=0.0, exp_avg_sq=clone[idx {seed_i}] at dim-1 idx {ins})")
    vr = res["verify"]
    if vr is not None:
        print("  verify FP64 max diff:    ", ", ".join(f"{k}={v:.2e}" for k, v in vr["fp64"].items()))
        print("  verify FP32 max diff:    ", ", ".join(f"{k}={v:.2e}" for k, v in vr["fp32"].items()))
        print("  verify ORT FP32 max diff:", ", ".join(f"{k}={v:.2e}" for k, v in vr["ort_fp32"].items()))
        print("  verify ORT FP16 max diff:", ", ".join(f"{k}={v:.2e}" for k, v in vr["ort_fp16"].items()))
        print("  verify non-basic deltas: ", ", ".join(f"{k}={v:.2e}" for k, v in vr["nonbasic_deltas"].items()))
        print(f"  verify opt.pt:            {vr['opt']}")


if __name__ == "__main__":
    main()
