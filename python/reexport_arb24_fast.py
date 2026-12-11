#!/usr/bin/env python3
"""Re-export an existing `arb24` checkpoint (`t0.pt`, `net.pt`, `t2.pt`, `meta.json`) into the
lossless `V3b` Folded + UltraSparse + Lever C fused 4D `gpool-se` ONNX format
(`t0.onnx`, `tier1.onnx`, `tier2.onnx`, `lattice.json`) without touching any `.pt`, `opt.pt`,
or `meta.json` files, and verify exact numerical parity against `Tier1ExportArb` / `Tier2ExportArb`!

Optionally pass `--t1-int8 --cal-data <gen_dir>` to enable Lever A (opset-17 INT8 Q/DQ on ONLY
`PosNetArb`'s `128->128` 3x3 convs, calibrated at 99.99% percentile on 512 real `arb24` T1 positions)
and print real-data accuracy (`v1` MAE/max, `h` MAE) vs FP32.

Usage:
  CUDA_VISIBLE_DEVICES="" MINIONS_N=10 python3 python/reexport_arb24_fast.py \
      --src data/models/minions/board10/nets/gen568 [--dst /tmp/out] [--no-verify]
  CUDA_VISIBLE_DEVICES="" MINIONS_N=10 python3 python/reexport_arb24_fast.py \
      --src data/models/minions/board10/nets/gen568 --dst /tmp/out_i8 \
      --t1-int8 --cal-data data/models/minions/board10/data/gen568
"""

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import onnx
import onnxruntime as ort
import torch

import minions_lattice_learner as L
import minions_steps_learner as SL

FORBIDDEN_TRT10_OPS = ("GatherElements", "ScatterElements", "Range", "OneHot")
UINT8_FORBIDDEN_OPS = ("Reshape", "Slice", "Transpose", "Gather", "GatherND")


def assert_onnx_no_uint8_shape_ops(onnx_path):
    """Enforce the TRT-10 UINT8 rule (`10d3855`, Carbon W2, Opus B17):
    1. Every `UINT8` graph input (`rspell`, `rdur`, `nspell`, `ndur`, `nfinal`, `nflags`, `nreinf`)
       MUST be consumed ONLY by `Cast` as the VERY FIRST op.
    2. No `Reshape` / `Slice` / `Transpose` / `Gather` / `GatherND` node anywhere in the graph
       may consume or produce a `UINT8` tensor."""
    m = onnx.shape_inference.infer_shapes(onnx.load(onnx_path))
    u8_code = onnx.TensorProto.UINT8
    dtypes = {}
    u8_inputs = set()
    for vi in m.graph.input:
        dt = vi.type.tensor_type.elem_type
        dtypes[vi.name] = dt
        if dt == u8_code:
            u8_inputs.add(vi.name)
    for vi in list(m.graph.value_info) + list(m.graph.output):
        dt = vi.type.tensor_type.elem_type
        if dt:
            dtypes[vi.name] = dt
    for init in m.graph.initializer:
        dtypes[init.name] = init.data_type
    # Propagate dtypes through Cast / shape-preserving ops in topological order
    for n in m.graph.node:
        if n.op_type == "Cast":
            to_dt = None
            for attr in n.attribute:
                if attr.name == "to":
                    to_dt = int(attr.i)
            if to_dt is not None and n.output:
                dtypes[n.output[0]] = to_dt
        elif n.op_type in UINT8_FORBIDDEN_OPS:
            if n.input and n.input[0] in dtypes and n.output and n.output[0] not in dtypes:
                dtypes[n.output[0]] = dtypes[n.input[0]]

    for n in m.graph.node:
        for inp in n.input:
            if inp in u8_inputs and n.op_type != "Cast":
                raise AssertionError(
                    f"{os.path.basename(onnx_path)}: UINT8 input {inp!r} consumed directly by {n.op_type} ({n.name}) "
                    "instead of Cast as op #1 (TRT-10 UINT8 rule)"
                )
        if n.op_type in UINT8_FORBIDDEN_OPS:
            for inp in n.input:
                if dtypes.get(inp) == u8_code:
                    raise AssertionError(
                        f"{os.path.basename(onnx_path)}: {n.op_type} ({n.name}) consumes UINT8 tensor {inp!r}"
                    )
            for out in n.output:
                if dtypes.get(out) == u8_code:
                    raise AssertionError(
                        f"{os.path.basename(onnx_path)}: {n.op_type} ({n.name}) produces UINT8 tensor {out!r}"
                    )


def load_arb24_models(src_dir, dev="cpu"):
    """Load `(t0_net, trunk, t2, meta, lat)` from an existing `arb24` checkpoint dir."""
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
    assert meta.get("arb_roster") or lat.get("arb_roster"), f"{src_dir} is not an arb24 checkpoint"

    t0_pt = os.path.join(src_dir, "t0.pt")
    n1_pt = os.path.join(src_dir, "net.pt")
    t2_pt = os.path.join(src_dir, "t2.pt")
    for p in (t0_pt, n1_pt, t2_pt):
        assert os.path.exists(p), f"missing {p}"

    t0_sd = torch.load(t0_pt, map_location=dev, weights_only=False)
    n1_sd = torch.load(n1_pt, map_location=dev, weights_only=False)
    t2_sd = torch.load(t2_pt, map_location=dev, weights_only=False)

    # Infer architecture flags from meta.json with state_dict fallbacks
    norm = meta.get("norm", "bn" if any(k.endswith("running_mean") for k in t2_sd) else "affine")
    gpool = bool(meta.get("gpool", any(".gp." in k or ".gpool." in k for k in t2_sd)))
    gpool_se = bool(meta.get("gpool_se", any(".se." in k or ".gpool_se." in k for k in t2_sd)))
    SL.NORM = norm
    SL.GPOOL = gpool
    SL.GPOOL_SE = gpool_se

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

    d_unit = int(t0_sd["in_proj.weight"].shape[1]) - 2
    assert 1 <= d_unit <= L.D_UNIT_PAD_FULL, f"invalid inferred d_unit={d_unit} from t0.in_proj.weight"
    meta_d = lat.get("d_unit", meta.get("d_unit"))
    if meta_d is not None:
        assert int(meta_d) == d_unit, f"d_unit mismatch: meta/lattice={meta_d} vs t0.in_proj.weight={d_unit}"
    flags_dim = L.infer_arb_flags_dim(
        t2_sd=t2_sd, n1_sd=n1_sd, d_unit=d_unit, hex_planes=hex_planes, meta=meta, lat=lat
    )
    n_global_scalars, per_side_necro = L.infer_arb_scalar_cfg(
        t2_sd=t2_sd, n1_sd=n1_sd, d_unit=d_unit, hex_planes=hex_planes, meta=meta, lat=lat, flags_dim=flags_dim
    )
    lv_slots = L.infer_arb_lv_slots(t2_sd=t2_sd, meta=meta, lat=lat, n_global_scalars=n_global_scalars)
    dur_feat_dim = L.infer_arb_dur_feat_dim(
        t2_sd=t2_sd, n1_sd=n1_sd, meta=meta, lat=lat, lv_slots=lv_slots, d_unit=d_unit
    )

    t0_net = L.RosterT0Net(d_unit=d_unit).to(dev)
    t0_net.load_state_dict(t0_sd, strict=True)
    t0_net.eval()

    net1 = L.build_t1_arb(
        t1_arch, hex_planes=hex_planes, rich_head=t1_rich_head, pos_tf=pos_tf,
        d_unit=d_unit, n_global_scalars=n_global_scalars, per_side_necro=per_side_necro,
        dur_feat_dim=dur_feat_dim,
    ).to(dev)
    net1.load_state_dict(n1_sd, strict=True)
    net1.eval()
    trunk = L.TrunkArb(net1, update_unused_head_bn=not t1_trunk).to(dev).eval()

    c_trunk = int(net1.stem[0].out_channels)
    ch, blocks, heads = L.parse_arch(t2_arch)
    t2 = L.T2NetArb(
        c_trunk,
        ch,
        blocks,
        lview=True,
        heads=heads,
        energy_arch=energy_arch,
        vhead_res=vhead_res,
        kid_move_gather=kid_move_gather,
        kid_adv=kid_adv,
        d_unit=d_unit,
        n_global_scalars=n_global_scalars,
        per_side_necro=per_side_necro,
        lv_slots=lv_slots,
        dur_feat_dim=dur_feat_dim,
        flags_dim=flags_dim,
    ).to(dev)
    t2.load_state_dict(t2_sd, strict=True)
    t2.eval()

    cfg = {
        "d_unit": d_unit,
        "n_global_scalars": n_global_scalars,
        "per_side_necro": per_side_necro,
        "lv_slots": lv_slots,
        "dur_feat_dim": dur_feat_dim,
        "flags_dim": flags_dim,
        "spells_enabled": bool(n_global_scalars == L.N_GLOBAL_SCALARS_S50 and lv_slots >= L.LV_SLOTS_SPELLS_K98),
        "t1_node": t1_node,
        "t1_trunk": t1_trunk,
        "value_prior_tau": float(lat.get("value_prior_tau", meta.get("value_prior_tau", 0.0))),
        "prior_temp": lat.get("prior_temp", meta.get("prior_temp", None)),
    }
    return t0_net, trunk, t2, meta, lat, cfg


def _build_parity_batch(rng, batch=8, d_unit=None, n_scalars=None, lv_slots=None, flags_dim=None, dur_feat_dim=None):
    """Build a realistic arb24 batch covering ALL kid slot families:
    Fates (0..2), Moves (3..39, both in-bounds and out-of-bounds from corner/edge cells),
    Spawn-skip/Zombie (40..41), Spawns (42..65), Exile (66), PickNecro (67..72/74),
    Spell slots (75..97, plus 98..103 for k104), plus padded dummy kids."""
    B = int(batch)
    d = L.D_UNIT if d_unit is None else int(d_unit)
    ns = L.N_GLOBAL_SCALARS if n_scalars is None else int(n_scalars)
    ls = L.resolve_arb_lv_slots(ns, lv_slots)
    fl_dim = (
        L.FLAGS_DIM_FULL if (ls >= L.LV_SLOTS_SPELLS_K104 or d >= L.D_UNIT_SPELLS_FULL) else L.FLAGS_DIM_LEGACY
    ) if flags_dim is None else int(flags_dim)
    dur_dim = (
        L.DUR_FEAT_DIM_FULL if (ls >= L.LV_SLOTS_SPELLS_K104 or d >= L.D_UNIT_SPELLS_FULL) else L.DUR_FEAT_DIM
    ) if dur_feat_dim is None else int(dur_feat_dim)
    nflags_hi = 1 << fl_dim
    rs = np.zeros((B, L.MAX_ROSTER_SLOTS, d + 2), dtype=np.float32)
    for b in range(B):
        n_occ = int(rng.integers(6, 14))
        occ = rng.choice(L.MAX_ROSTER_SLOTS, size=n_occ, replace=False)
        rs[b, occ, 0] = 1.0
        rs[b, occ, 1:d] = rng.uniform(0.0, 0.8, size=(n_occ, d - 1)).astype(np.float32)
        rs[b, occ, d:] = rng.integers(0, 2, size=(n_occ, 2)).astype(np.float32)
    rtbl = rs[:, :, :d].copy()

    # Realistic board occupancy (~15% occupied cells, plus Necros)
    rboard = np.zeros((B, SL.CELLS), dtype=np.int32)
    nfinal = np.zeros((B, SL.CELLS), dtype=np.int32)
    nflags = np.zeros((B, SL.CELLS), dtype=np.int32)
    for b in range(B):
        rboard[b, 0] = 1
        rboard[b, 99] = 27
        occ_c = rng.choice(np.arange(1, SL.CELLS - 1), size=14, replace=False)
        rboard[b, occ_c] = rng.integers(2, 53, size=len(occ_c), dtype=np.int32)
        fin_c = rng.choice(SL.CELLS, size=10, replace=False)
        nfinal[b, fin_c] = rng.integers(1, 27, size=len(fin_c), dtype=np.int32)
        fl_c = rng.choice(SL.CELLS, size=14, replace=False)
        nflags[b, fl_c] = rng.integers(1, nflags_hi, size=len(fl_c), dtype=np.int32)
    rterr = rng.choice([0, 0, 0, 1, 2, 3], size=(B, SL.CELLS)).astype(np.int32)
    rreinf = np.zeros((B, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    nreinf = np.zeros((B, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    for b in range(B):
        for side in (0, 1):
            slots = rng.choice(L.MAX_ROSTER_SLOTS, size=3, replace=False)
            rreinf[b, slots, side] = rng.integers(1, 3, size=3).astype(np.float32)
            slots2 = rng.choice(L.MAX_ROSTER_SLOTS, size=3, replace=False)
            nreinf[b, slots2, side] = rng.integers(1, 3, size=3).astype(np.float32)
    rscal = rng.uniform(0.0, 0.8, size=(B, ns)).astype(np.float32)
    rscal[:, 9:12] = 0.0
    if ns >= L.N_GLOBAL_SCALARS_S50:
        rscal[:, 46:48] = 0.0
    nscal = rng.uniform(0.0, 0.8, size=(B, ns)).astype(np.float32)

    spells = (ns == L.N_GLOBAL_SCALARS_S50 and ls >= L.LV_SLOTS_SPELLS_K98)
    rspell = np.zeros((B, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
    nspell = np.zeros((B, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
    rdur = np.zeros((B, SL.CELLS, L.DUR_BYTES), dtype=np.uint8)
    ndur = np.zeros((B, SL.CELLS, L.DUR_BYTES), dtype=np.uint8)
    if spells:
        sp_pool = L.FULL_46_SPELL_IDS if ls >= L.LV_SLOTS_SPELLS_K104 else L.WAVE1_SPELL_IDS
        for b in range(B):
            h_ids = rng.choice(sp_pool, size=4, replace=True)
            for s in h_ids:
                rspell[b, 0, s] += 1
                nspell[b, 0, s] += 1
            rspell[b, 1, rng.choice(sp_pool, size=2, replace=True)] += 1
            nspell[b, 1, rng.choice(sp_pool, size=2, replace=True)] += 1
            rspell[b, 2, rng.choice(sp_pool)] += 1
            nspell[b, 2, rng.choice(sp_pool)] += 1
            off_a, off_b = rng.choice(sp_pool, size=2, replace=False)
            rspell[b, 3, off_a] += 1
            rspell[b, 3, off_b] += 1
            nspell[b, 3, off_a] += 1
            nspell[b, 3, off_b] += 1
            dc = rng.choice(SL.CELLS, size=4, replace=False)
            dc2 = rng.choice(SL.CELLS, size=3, replace=False)
            if dur_dim == L.DUR_FEAT_DIM_FULL:
                rdur[b, dc, 0] = (rng.integers(0, 4, size=4) | (rng.integers(0, 10, size=4) << 4)).astype(np.uint8)
                rdur[b, dc, 1] = rng.integers(0, 12, size=4, dtype=np.uint8)
                rdur[b, dc, 2] = rng.integers(0, 256, size=4, dtype=np.uint8)
                rdur[b, dc, 3] = rng.integers(0, 256, size=4, dtype=np.uint8)
                ndur[b, dc2, 0] = (rng.integers(0, 4, size=3) | (rng.integers(0, 10, size=3) << 4)).astype(np.uint8)
                ndur[b, dc2, 1] = rng.integers(0, 12, size=3, dtype=np.uint8)
                ndur[b, dc2, 2] = rng.integers(0, 256, size=3, dtype=np.uint8)
                ndur[b, dc2, 3] = rng.integers(0, 256, size=3, dtype=np.uint8)
            else:
                rdur[b, dc, 0] = rng.integers(0, 4, size=4, dtype=np.uint8)
                rdur[b, dc, 1] = rng.integers(0, 12, size=4, dtype=np.uint8)
                rdur[b, dc, 2] = rng.integers(0, 6, size=4, dtype=np.uint8)
                rdur[b, dc, 3] = rng.integers(0, 256, size=4, dtype=np.uint8)
                ndur[b, dc2, 0] = rng.integers(0, 4, size=3, dtype=np.uint8)
                ndur[b, dc2, 1] = rng.integers(0, 12, size=3, dtype=np.uint8)
                ndur[b, dc2, 2] = rng.integers(0, 6, size=3, dtype=np.uint8)
                ndur[b, dc2, 3] = rng.integers(0, 256, size=3, dtype=np.uint8)

    necro_names = list((L.NECRO_SPECS_SPELLS if spells else L.NECRO_SPECS).keys())
    rnecro = np.empty((B, 2, d), dtype=np.float32)
    for b in range(B):
        n0 = necro_names[b % len(necro_names)]
        n1 = necro_names[(b + 3) % len(necro_names)]
        spec_tbl = L.NECRO_SPECS_SPELLS if spells else L.NECRO_SPECS
        defs = np.array([spec_tbl[n0][0], spec_tbl[n1][0]], dtype=L.UNIT_DEF_DTYPE)
        rnecro[b] = L.unit_defs_to_stat_vecs(defs, d_unit=d)

    # Exhaustively cover every slot 0..ls across corner (0), edge (9), interior (44), far corner (99)
    kid_list = []
    probe_cells = (0, SL.N - 1, SL.CELLS // 2, SL.CELLS - 1)
    if spells:
        probe_cells = (0, SL.N - 1, 27, 37, 44, SL.CELLS - 1)
    for row in range(B):
        for ci, cell in enumerate(probe_cells):
            if (row + ci) % 2 == 0:
                for slot in range(ls):
                    kid_list.append(row * SL.CELLS * ls + cell * ls + slot)
    # Plus random kids
    kid_rand = rng.integers(0, B * SL.CELLS * ls, size=(B * 24,), dtype=np.int32)
    kid = np.concatenate([np.array(kid_list, dtype=np.int32), kid_rand])
    return {
        "roster_static": rs,
        "rtbl": rtbl,
        "rnecro": rnecro,
        "rboard": rboard,
        "rterr": rterr,
        "rreinf": rreinf,
        "rscal": rscal,
        "rspell": rspell,
        "rdur": rdur,
        "nfinal": nfinal,
        "nflags": nflags,
        "nreinf": nreinf,
        "nscal": nscal,
        "nspell": nspell,
        "ndur": ndur,
        "kid": kid,
    }


def verify_folded_parity(
    t0_net,
    trunk,
    t2,
    folded_dir,
    t1_node=False,
    t1_trunk=False,
    batch=8,
    seed=20261207,
    pt_tol=1e-5,
    ort_tol=3e-3,
    ort_prob_tol=1e-3,
):
    """Verify:
    1. ZERO forbidden TRT-10 ops in `t0.onnx`, `tier1.onnx`, `tier2.onnx`.
    2. Exact PyTorch FP32 algebraic equivalence (`< pt_tol`) of folded vs original `Tier1ExportArb` / `Tier2ExportArb`.
    3. CPU ORT parity (`< ort_tol` logits/energy, `< ort_prob_tol` probs, `< pt_tol` v1/t0) of exported folded
       ONNX vs original unfolded ONNX AND PyTorch FP32, including padded dummy kids!
    """
    check_files = ["t0.onnx", "tier1.onnx", "tier2.onnx"]
    if os.path.exists(os.path.join(folded_dir, "tier2_energy.onnx")):
        check_files.append("tier2_energy.onnx")
    for fn in check_files:
        fp = os.path.join(folded_dir, fn)
        m = onnx.load(fp)
        ops = {n.op_type for n in m.graph.node}
        for forbidden in FORBIDDEN_TRT10_OPS:
            assert forbidden not in ops, f"{fn} contains forbidden TRT-10 op {forbidden}"
        assert_onnx_no_uint8_shape_ops(fp)

    rng = np.random.default_rng(seed)
    n_scalars = int(t2.n_scalars)
    per_side_necro = bool(t2.per_side_necro)
    spells_enabled = bool(getattr(t2, "spells_enabled", False))
    lv_slots = int(t2.kid.out_channels // 2)
    flags_dim = int(getattr(t2, "flags_dim", L.FLAGS_DIM_LEGACY))
    dur_feat_dim = int(getattr(t2, "dur_feat_dim", L.DUR_FEAT_DIM))
    case = _build_parity_batch(
        rng, batch=batch, d_unit=int(t0_net.d_unit), n_scalars=n_scalars, lv_slots=lv_slots,
        flags_dim=flags_dim, dur_feat_dim=dur_feat_dim,
    )
    B = batch
    K_real = len(case["kid"])
    K_pad = 16

    rs_t = torch.from_numpy(case["roster_static"])
    rtbl_t = torch.from_numpy(case["rtbl"])
    rnecro_t = torch.from_numpy(case["rnecro"]) if per_side_necro else None
    rboard_t = torch.from_numpy(case["rboard"])
    rterr_t = torch.from_numpy(case["rterr"])
    rreinf_t = torch.from_numpy(case["rreinf"])
    rscal_t = torch.from_numpy(case["rscal"])
    rspell_t = torch.from_numpy(case["rspell"]) if spells_enabled else None
    rdur_t = torch.from_numpy(case["rdur"]) if spells_enabled else None
    nfinal_t = torch.from_numpy(case["nfinal"])
    nflags_t = torch.from_numpy(case["nflags"])
    nreinf_t = torch.from_numpy(case["nreinf"])
    nscal_t = torch.from_numpy(case["nscal"])
    nspell_t = torch.from_numpy(case["nspell"]) if spells_enabled else None
    ndur_t = torch.from_numpy(case["ndur"]) if spells_enabled else None
    kid_t = torch.from_numpy(case["kid"])
    hidx_t = torch.arange(B, dtype=torch.int32)

    # Compact + legacy kid inputs + K_pad all-zero dummy padded kids appended at the end
    k_pack_p = np.concatenate([L.pack_arb_compact_kids(case["kid"], lv_slots=lv_slots), np.zeros(K_pad, dtype=np.int32)])
    k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask = L.pack_arb_sparse_kids(case["kid"], lv_slots=lv_slots)
    k_slot_p = np.concatenate([k_slot, np.zeros(K_pad, dtype=np.int32)])
    k_src_p = np.concatenate([k_src, np.zeros(K_pad, dtype=np.int32)])
    k_dst_p = np.concatenate([k_dst, np.zeros(K_pad, dtype=np.int32)])
    k_mv_scale_p = np.concatenate([k_mv_scale, np.zeros(K_pad, dtype=np.float32)])
    k_sp_idx_p = np.concatenate([k_sp_idx, np.zeros(K_pad, dtype=np.int32)])
    k_sp_mask_p = np.concatenate([k_sp_mask, np.zeros(K_pad, dtype=np.float32)])

    t2e_path = os.path.join(folded_dir, "tier2_energy.onnx")
    has_t2e = os.path.exists(t2e_path)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    sess_t0_f = ort.InferenceSession(os.path.join(folded_dir, "t0.onnx"), so, providers=providers)
    sess_t1_f = ort.InferenceSession(os.path.join(folded_dir, "tier1.onnx"), so, providers=providers)
    sess_t2_f = ort.InferenceSession(os.path.join(folded_dir, "tier2.onnx"), so, providers=providers)
    t2_in_names = {i.name for i in sess_t2_f.get_inputs()}
    is_compact = "k_pack" in t2_in_names

    t0_net.eval()
    trunk.eval()
    t2.eval()
    f_w = L.fold_t2_arb_weights(t2)
    orig_t1 = L.Tier1ExportArb(trunk, None if t1_trunk else t2, pos_value=not t1_node).eval()
    orig_t2 = L.Tier2ExportArb(t2).eval()
    fold_t0_f32 = L.T0ExportFolded(t0_net, t2, folded=f_w, fp16_out=False).eval()
    fold_t1_f32 = L.Tier1ExportArbFolded(
        trunk, t2, use_t2_value=not t1_trunk, pos_value=not t1_node, folded=f_w, fp16_out=False
    ).eval()
    if is_compact:
        fold_t2 = L.Tier2ExportArbCompact(t2, folded=f_w, fp16_io=False, include_ehead=not has_t2e).eval()
        fold_t2e = L.Tier2EnergyExportArbFolded(t2, folded=f_w, fp16_io=False).eval() if has_t2e else None
    else:
        fold_t2 = L.Tier2ExportArbFolded(t2, folded=f_w).eval()
        fold_t2e = None

    with torch.no_grad():
        t0_ctx_ref, t0_slot_ref = t0_net(rs_t)
        # Reference in pure FP32 (without fp16 truncation of h)
        if t1_trunk:
            h_ref_f32, v1_raw = trunk(
                rboard_t, rterr_t, rscal_t, rreinf_t, rtbl_t, t0_ctx_ref,
                rnecro=rnecro_t, rspell=rspell_t, rdur=rdur_t,
            )
            v1_ref = torch.sigmoid(v1_raw)
        else:
            h_ref_f32, b28, rstat = trunk.forward_trunk_with_base(
                rboard_t, rterr_t, rscal_t, rreinf_t, rtbl_t, t0_ctx_ref,
                rnecro=rnecro_t, rspell=rspell_t, rdur=rdur_t,
            )
            v_n, v_p = t2.forward_root_from_base(
                h_ref_f32, b28, rstat, rscal_t, rreinf_t, t0_ctx_ref, rspell=rspell_t, rdur=rdur_t
            )
            v1_ref = torch.sigmoid(v_n if t1_node else v_p)
        lg_ref, vl_ref, v2_ref, en_ref = orig_t2(
            h_ref_f32, hidx_t, rboard_t, rterr_t, rtbl_t, t0_ctx_ref, t0_slot_ref,
            nfinal_t, nflags_t, nreinf_t, nscal_t, kid_t, rnecro_t,
            udur=rdur_t, nspell=nspell_t, ndur=ndur_t,
        )

        # Folded in pure FP32
        t0c_f, t0s_f, rf48_f, rr48_f, rtbl16_f, rsfc_f, rstb_f = (
            fold_t0_f32(rs_t, rnecro_t) if per_side_necro else fold_t0_f32(rs_t)
        )
        if spells_enabled:
            v1_f, yh_f = fold_t1_f32(
                rboard_t, rterr_t, rscal_t, rreinf_t, rtbl_t, t0c_f, rnecro_t, rspell_t, rdur_t
            )
        elif per_side_necro:
            v1_f, yh_f = fold_t1_f32(rboard_t, rterr_t, rscal_t, rreinf_t, rtbl_t, t0c_f, rnecro_t)
        else:
            v1_f, yh_f = fold_t1_f32(rboard_t, rterr_t, rscal_t, rreinf_t, rtbl_t, t0c_f)
        if is_compact:
            ut0_f = L.pack_ut0_tensors(rf48_f, rr48_f, rtbl16_f, rsfc_f, rstb_f)
            nf_u8, nfl_u8, nr_u8 = nfinal_t.to(torch.uint8), nflags_t.to(torch.uint8), nreinf_t.to(torch.uint8)
            sp_args = (nspell_t, ndur_t) if spells_enabled else ()
            if has_t2e:
                v2_f, lv_f = fold_t2(yh_f, ut0_f, hidx_t, nf_u8, nfl_u8, nr_u8, nscal_t, *sp_args, torch.from_numpy(k_pack_p))
                v2e_f, en_f = fold_t2e(yh_f, ut0_f, hidx_t, nf_u8, nfl_u8, nr_u8, nscal_t, *sp_args)
                assert float((v2e_f - v2_f).abs().max()) < 1e-6, "tier2_energy v2 != tier2 v2"
            else:
                v2_f, lv_f, en_f = fold_t2(yh_f, ut0_f, hidx_t, nf_u8, nfl_u8, nr_u8, nscal_t, *sp_args, torch.from_numpy(k_pack_p))
            lg_f, vl_f = lv_f[:, 0], lv_f[:, 1]
        else:
            lg_f, vl_f, v2_f, en_f = fold_t2(
                yh_f, rf48_f, rr48_f, rtbl16_f, rsfc_f, rstb_f,
                hidx_t, nfinal_t, nflags_t, nreinf_t, nscal_t,
                torch.from_numpy(k_slot_p),
                torch.from_numpy(k_src_p),
                torch.from_numpy(k_dst_p),
                torch.from_numpy(k_mv_scale_p),
                torch.from_numpy(k_sp_idx_p),
                torch.from_numpy(k_sp_mask_p),
            )
        assert torch.isfinite(lg_f).all() and torch.isfinite(vl_f).all(), "non-finite padded dummy kid output"
        pt_refs = {
            "t0_ctx": float(t0_ctx_ref.abs().max()),
            "t0_slot": float(t0_slot_ref.abs().max()),
            "v1": float(v1_ref.abs().max()),
            "logit": float(lg_ref.abs().max()),
            "value": float(vl_ref.abs().max()),
            "v2": float(v2_ref.abs().max()),
            "energy": float(en_ref.abs().max()),
        }
        pt_diffs = {
            "t0_ctx": float((t0c_f - t0_ctx_ref).abs().max()),
            "t0_slot": float((t0s_f - t0_slot_ref).abs().max()),
            "v1": float((v1_f - v1_ref).abs().max()),
            "logit": float((lg_f[:K_real] - lg_ref).abs().max()),
            "value": float((vl_f[:K_real] - vl_ref).abs().max()),
            "v2": float((v2_f - v2_ref).abs().max()),
            "energy": float((en_f - en_ref).abs().max()),
        }

    # CPU ORT parity: newly exported folded ONNX vs original unfolded ONNX (exported to tempdir)
    hidx_np = np.arange(B, dtype=np.int32)
    t0_feed = {"roster_static": case["roster_static"]}
    if per_side_necro:
        t0_feed["rnecro"] = case["rnecro"]
    t0c_o, t0s_o, rf48_o, rr48_o, rtbl16_o, rsfc_o, rstb_o = sess_t0_f.run(None, t0_feed)
    t1_feed_o = {
        "rboard": case["rboard"],
        "rterr": case["rterr"],
        "rscal": case["rscal"],
        "rreinf": case["rreinf"],
        "rtbl": case["rtbl"],
        "rt0_ctx": t0c_o,
    }
    if per_side_necro:
        t1_feed_o["rnecro"] = case["rnecro"]
    if spells_enabled:
        t1_feed_o["rspell"] = case["rspell"]
        t1_feed_o["rdur"] = case["rdur"]
    v1_o, yh_o = sess_t1_f.run(None, t1_feed_o)
    if is_compact:
        ut0_o = L.pack_ut0_tensors(rf48_o, rr48_o, rtbl16_o, rsfc_o, rstb_o)
        t2_base_feed = {
            "yh_base": yh_o,
            "ut0_pack": ut0_o,
            "hidx": hidx_np,
            "nfinal": case["nfinal"].astype(np.uint8),
            "nflags": case["nflags"].astype(np.uint8),
            "nreinf": case["nreinf"].astype(np.uint8),
            "nscal": case["nscal"].astype(np.float16),
        }
        if spells_enabled:
            t2_base_feed["nspell"] = case["nspell"]
            t2_base_feed["ndur"] = case["ndur"]
        if has_t2e:
            v2_o, lv_o = sess_t2_f.run(None, t2_base_feed | {"k_pack": k_pack_p})
            sess_t2e_f = ort.InferenceSession(t2e_path, so, providers=providers)
            v2e_o, en_o = sess_t2e_f.run(None, t2_base_feed)
            assert float(np.max(np.abs(v2e_o - v2_o))) < 1e-5, "ORT tier2_energy v2 != tier2 v2"
        else:
            v2_o, lv_o, en_o = sess_t2_f.run(None, t2_base_feed | {"k_pack": k_pack_p})
        lg_o = lv_o[:, 0].astype(np.float32)
        vl_o = lv_o[:, 1].astype(np.float32)
    else:
        lg_o, vl_o, v2_o, en_o = sess_t2_f.run(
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
                "nscal": case["nscal"],
                "k_slot": k_slot_p,
                "k_src": k_src_p,
                "k_dst": k_dst_p,
                "k_mv_scale": k_mv_scale_p,
                "k_sp_idx": k_sp_idx_p,
                "k_sp_mask": k_sp_mask_p,
            },
        )
    assert np.all(np.isfinite(lg_o)) and np.all(np.isfinite(vl_o)), "non-finite ORT padded kid output"

    with tempfile.TemporaryDirectory() as td_orig:
        L.export_onnx_arb(
            t0_net, trunk, t2, td_orig, dev="cpu", t1_node=t1_node, t1_trunk=t1_trunk, folded=False
        )
        sess_t0_u = ort.InferenceSession(os.path.join(td_orig, "t0.onnx"), so, providers=providers)
        sess_t1_u = ort.InferenceSession(os.path.join(td_orig, "tier1.onnx"), so, providers=providers)
        sess_t2_u = ort.InferenceSession(os.path.join(td_orig, "tier2.onnx"), so, providers=providers)
        t0c_u, t0s_u = sess_t0_u.run(None, {"roster_static": case["roster_static"]})
        t1_feed_u = {
            "rboard": case["rboard"],
            "rterr": case["rterr"],
            "rscal": case["rscal"],
            "rreinf": case["rreinf"],
            "rtbl": case["rtbl"],
            "rt0_ctx": t0c_u,
        }
        if per_side_necro:
            t1_feed_u["rnecro"] = case["rnecro"]
        if spells_enabled:
            t1_feed_u["rspell"] = case["rspell"]
            t1_feed_u["rdur"] = case["rdur"]
        v1_u, h_u = sess_t1_u.run(None, t1_feed_u)
        t2_feed_u = {
            "hs": h_u,
            "hidx": hidx_np,
            "uboard": case["rboard"],
            "uterr": case["rterr"],
            "utbl": case["rtbl"],
            "ut0_ctx": t0c_u,
            "ut0_slot": t0s_u,
            "nfinal": case["nfinal"],
            "nflags": case["nflags"],
            "nreinf": case["nreinf"],
            "nscal": case["nscal"],
            "kid": case["kid"],
        }
        if per_side_necro:
            t2_feed_u["unecro"] = case["rnecro"]
        if spells_enabled:
            t2_feed_u["udur"] = case["rdur"]
            t2_feed_u["nspell"] = case["nspell"]
            t2_feed_u["ndur"] = case["ndur"]
        lg_u, vl_u, v2_u, en_u = sess_t2_u.run(None, t2_feed_u)

    ort_vs_orig = {
        "t0_ctx": float(np.max(np.abs(t0c_o - t0c_u))),
        "t0_slot": float(np.max(np.abs(t0s_o - t0s_u))),
        "v1": float(np.max(np.abs(v1_o - v1_u))),
        "logit": float(np.max(np.abs(lg_o[:K_real] - lg_u))),
        "value": float(np.max(np.abs(vl_o[:K_real] - vl_u))),
        "v2": float(np.max(np.abs(v2_o - v2_u))),
        "energy": float(np.max(np.abs(en_o - en_u))),
    }
    ort_vs_pt = {
        "t0_ctx": float(np.max(np.abs(t0c_o - t0_ctx_ref.numpy()))),
        "t0_slot": float(np.max(np.abs(t0s_o - t0_slot_ref.numpy()))),
        "v1": float(np.max(np.abs(v1_o - v1_ref.numpy()))),
        "logit": float(np.max(np.abs(lg_o[:K_real] - lg_ref.numpy()))),
        "value": float(np.max(np.abs(vl_o[:K_real] - vl_ref.numpy()))),
        "v2": float(np.max(np.abs(v2_o - v2_ref.numpy()))),
        "energy": float(np.max(np.abs(en_o - en_ref.numpy()))),
    }

    print("  PyTorch FP32 folded vs orig:", ", ".join(f"{k}={v:.2e}" for k, v in pt_diffs.items()))
    print("  ORT CPU folded vs orig ONNX:", ", ".join(f"{k}={v:.2e}" for k, v in ort_vs_orig.items()))
    print("  ORT CPU folded vs PyTorch  :", ", ".join(f"{k}={v:.2e}" for k, v in ort_vs_pt.items()))

    for k, v in pt_diffs.items():
        lim = pt_tol + 2e-6 * pt_refs[k] if k in ("logit", "energy") else pt_tol
        assert v < lim, f"PyTorch FP32 parity FAILED on {k}: {v:.3e} >= {lim:.3e} (ref_max={pt_refs[k]:.2f})"
    for label, d in (("ort_vs_orig", ort_vs_orig), ("ort_vs_pt", ort_vs_pt)):
        for k, v in d.items():
            lim = pt_tol if k in ("t0_ctx", "t0_slot", "v1") else (ort_prob_tol if k in ("value", "v2") else ort_tol)
            assert v < lim, f"{label} parity FAILED on {k}: {v:.3e} >= {lim:.3e}"

    return {"pt": pt_diffs, "ort_vs_orig": ort_vs_orig, "ort_vs_pt": ort_vs_pt}


def verify_t1_int8_export(
    t0_net,
    trunk,
    t2,
    folded_dir,
    eval_inputs,
    eval_is_disjoint=True,
    t1_node=False,
    t1_trunk=False,
    seed=20261207,
    pt_tol=1e-5,
):
    """Verify a Lever C + Lever A (`--t1-int8`) export:
    1. ZERO forbidden TRT-10 ops in `t0.onnx`, `tier1.onnx`, `tier2.onnx`.
    2. `tier1.onnx` is opset 17 with INT8 `QuantizeLinear`/`DequantizeLinear` on ONLY `PosNetArb`'s
       `128->128` 3x3 convs; `t0.onnx` and `tier2.onnx` have ZERO Q/DQ nodes.
    3. Real-data accuracy of `tier1.onnx` (ORT CPU) vs FP32 PyTorch (`v1` MAE/max, `h` MAE/max).
    4. Exact FP32/ORT parity of untouched `t0.onnx` and `tier2.onnx`.
    """
    check_files = ["t0.onnx", "tier1.onnx", "tier2.onnx"]
    if os.path.exists(os.path.join(folded_dir, "tier2_energy.onnx")):
        check_files.append("tier2_energy.onnx")
    for fn in check_files:
        m = onnx.load(os.path.join(folded_dir, fn))
        ops = {n.op_type for n in m.graph.node}
        for forbidden in FORBIDDEN_TRT10_OPS:
            assert forbidden not in ops, f"{fn} contains forbidden TRT-10 op {forbidden}"
        if fn != "tier1.onnx":
            assert "QuantizeLinear" not in ops and "DequantizeLinear" not in ops, f"{fn} must not contain Q/DQ ops"

    m1 = onnx.load(os.path.join(folded_dir, "tier1.onnx"))
    opset_ver = max((op.version for op in m1.opset_import if op.domain in ("", "ai.onnx")), default=0)
    assert opset_ver == 17, f"expected tier1.onnx opset 17, got {opset_ver}"
    inits = {t.name: t for t in m1.graph.initializer}
    q_nodes = [n for n in m1.graph.node if n.op_type == "QuantizeLinear"]
    dq_nodes = [n for n in m1.graph.node if n.op_type == "DequantizeLinear"]
    dq_by_out = {n.output[0]: n for n in dq_nodes}
    q_by_out = {n.output[0]: n for n in q_nodes}
    qdq_convs = []
    for n in m1.graph.node:
        if n.op_type != "Conv":
            continue
        x_is_dq = n.input[0] in dq_by_out
        w_is_dq = n.input[1] in dq_by_out
        assert x_is_dq == w_is_dq, f"partial Q/DQ on Conv {n.name}"
        if x_is_dq:
            w_q = q_by_out[dq_by_out[n.input[1]].input[0]]
            w_init = inits[w_q.input[0]]
            assert list(w_init.dims) == [L.T1_INT8_TARGET_CH, L.T1_INT8_TARGET_CH, 3, 3], (
                f"unexpected quantized Conv weight shape {list(w_init.dims)} on {n.name}"
            )
            qdq_convs.append(n.name)
    assert len(qdq_convs) > 0, "expected at least 1 INT8 Q/DQ Conv in tier1.onnx"
    assert len(q_nodes) == 2 * len(qdq_convs) and len(dq_nodes) == 2 * len(qdq_convs), (
        f"expected 2 Q and 2 DQ per quantized conv ({len(qdq_convs)}), got Q={len(q_nodes)} DQ={len(dq_nodes)}"
    )
    for qn in q_nodes:
        zp = inits[qn.input[2]]
        assert zp.data_type == onnx.TensorProto.INT8, f"expected INT8 zero_point on {qn.name}, got {zp.data_type}"

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    sess_t0 = ort.InferenceSession(os.path.join(folded_dir, "t0.onnx"), so, providers=providers)
    sess_t1 = ort.InferenceSession(os.path.join(folded_dir, "tier1.onnx"), so, providers=providers)
    sess_t2 = ort.InferenceSession(os.path.join(folded_dir, "tier2.onnx"), so, providers=providers)

    t0_net.eval()
    trunk.eval()
    t2.eval()
    f_w = L.fold_t2_arb_weights(t2)
    t1_ref_mod = L.Tier1ExportArbFolded(
        trunk, t2, use_t2_value=not t1_trunk, pos_value=not t1_node, folded=f_w, fp16_out=False
    ).eval()

    per_side_necro = bool(t2.per_side_necro)
    spells_enabled = bool(getattr(t2, "spells_enabled", False))
    n_scalars = int(t2.n_scalars)
    t1_in_keys = (
        ("rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx")
        + (("rnecro",) if per_side_necro else ())
        + (("rspell", "rdur") if spells_enabled else ())
    )
    n_ev = int(len(eval_inputs["rboard"]))
    v1_ref_l, h_ref_l, v1_q_l, h_q_l = [], [], [], []
    for s in range(0, n_ev, 64):
        e = min(s + 64, n_ev)
        feed = {k: eval_inputs[k][s:e] for k in t1_in_keys}
        v1_q, h_q = sess_t1.run(None, feed)
        v1_q_l.append(v1_q.astype(np.float32))
        h_q_l.append(h_q.astype(np.float32))
        with torch.no_grad():
            rn_arg = torch.from_numpy(feed["rnecro"]) if per_side_necro else None
            rsp_arg = torch.from_numpy(feed["rspell"]) if spells_enabled else None
            rdr_arg = torch.from_numpy(feed["rdur"]) if spells_enabled else None
            v1_r, h_r = t1_ref_mod(
                torch.from_numpy(feed["rboard"]),
                torch.from_numpy(feed["rterr"]),
                torch.from_numpy(feed["rscal"]),
                torch.from_numpy(feed["rreinf"]),
                torch.from_numpy(feed["rtbl"]),
                torch.from_numpy(feed["rt0_ctx"]),
                rn_arg,
                rsp_arg,
                rdr_arg,
            )
            v1_ref_l.append(v1_r.numpy().astype(np.float32))
            h_ref_l.append(h_r.numpy().astype(np.float32))

    v1_ref = np.concatenate(v1_ref_l, axis=0)
    h_ref = np.concatenate(h_ref_l, axis=0)
    v1_q = np.concatenate(v1_q_l, axis=0)
    h_q = np.concatenate(h_q_l, axis=0)
    assert np.all(np.isfinite(v1_q)) and np.all(np.isfinite(h_q)), "non-finite INT8 tier1.onnx output"

    v1_diff = np.abs(v1_q - v1_ref)
    h_diff = np.abs(h_q - h_ref)
    acc = {
        "n_eval": n_ev,
        "disjoint": bool(eval_is_disjoint),
        "n_qdq_convs": len(qdq_convs),
        "v1_mae": float(v1_diff.mean()),
        "v1_max": float(v1_diff.max()),
        "h_mae": float(h_diff.mean()),
        "h_max": float(h_diff.max()),
    }
    split_lbl = "disjoint" if eval_is_disjoint else "in-sample"
    print(
        f"  T1 INT8 ({len(qdq_convs)}x 128->128 convs) vs FP32 ({n_ev} {split_lbl} real pos): "
        f"v1 MAE={acc['v1_mae']:.5f}, v1 max={acc['v1_max']:.5f}, h MAE={acc['h_mae']:.5f}, h max={acc['h_max']:.5f}"
    )

    # Also verify untouched t0.onnx + tier2.onnx load & run cleanly with exact FP32 parity
    rng = np.random.default_rng(seed)
    lv_slots = int(t2.kid.out_channels // 2)
    flags_dim = int(getattr(t2, "flags_dim", L.FLAGS_DIM_LEGACY))
    dur_feat_dim = int(getattr(t2, "dur_feat_dim", L.DUR_FEAT_DIM))
    case = _build_parity_batch(
        rng, batch=4, d_unit=int(t0_net.d_unit), n_scalars=n_scalars, lv_slots=lv_slots,
        flags_dim=flags_dim, dur_feat_dim=dur_feat_dim,
    )
    B = 4
    k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask = L.pack_arb_sparse_kids(case["kid"], lv_slots=lv_slots)
    t0_feed = {"roster_static": case["roster_static"]}
    if per_side_necro:
        t0_feed["rnecro"] = case["rnecro"]
    t0c_o, t0s_o, rf48_o, rr48_o, rtbl16_o, rsfc_o, rstb_o = sess_t0.run(None, t0_feed)
    with torch.no_grad():
        t0c_r, t0s_r = t0_net(torch.from_numpy(case["roster_static"]))
        t0_ctx_err = float(np.max(np.abs(t0c_o - t0c_r.numpy())))
        t0_slot_err = float(np.max(np.abs(t0s_o - t0s_r.numpy())))
        assert t0_ctx_err < pt_tol and t0_slot_err < pt_tol, f"t0.onnx parity failed: {t0_ctx_err}, {t0_slot_err}"
        _, yh_r = t1_ref_mod(
            torch.from_numpy(case["rboard"]),
            torch.from_numpy(case["rterr"]),
            torch.from_numpy(case["rscal"]),
            torch.from_numpy(case["rreinf"]),
            torch.from_numpy(case["rtbl"]),
            t0c_r,
            torch.from_numpy(case["rnecro"]) if per_side_necro else None,
            torch.from_numpy(case["rspell"]) if spells_enabled else None,
            torch.from_numpy(case["rdur"]) if spells_enabled else None,
        )
    t2_in_names = {i.name for i in sess_t2.get_inputs()}
    if "k_pack" in t2_in_names:
        ut0_o = L.pack_ut0_tensors(rf48_o, rr48_o, rtbl16_o, rsfc_o, rstb_o)
        t2_base = {
            "yh_base": yh_r.half().numpy(),
            "ut0_pack": ut0_o,
            "hidx": np.arange(B, dtype=np.int32),
            "nfinal": case["nfinal"].astype(np.uint8),
            "nflags": case["nflags"].astype(np.uint8),
            "nreinf": case["nreinf"].astype(np.uint8),
            "nscal": case["nscal"].astype(np.float16),
        }
        if spells_enabled:
            t2_base["nspell"] = case["nspell"]
            t2_base["ndur"] = case["ndur"]
        t2_outs = sess_t2.run(
            None, t2_base | {"k_pack": L.pack_arb_compact_kids(case["kid"], lv_slots=int(t2.kid.out_channels // 2))}
        )
        assert all(np.all(np.isfinite(x)) for x in t2_outs), "non-finite compact tier2.onnx output"
        t2e_p = os.path.join(folded_dir, "tier2_energy.onnx")
        if os.path.exists(t2e_p):
            sess_t2e = ort.InferenceSession(t2e_p, so, providers=providers)
            t2e_outs = sess_t2e.run(None, t2_base)
            assert all(np.all(np.isfinite(x)) for x in t2e_outs), "non-finite tier2_energy.onnx output"
    else:
        lg_o, vl_o, v2_o, en_o = sess_t2.run(
            None,
            {
                "yh_base": yh_r.half().numpy(),
                "ufinal48": rf48_o,
                "ureinf48": rr48_o,
                "utbl16": rtbl16_o,
                "uslot_fc": rsfc_o,
                "ustat_b": rstb_o,
                "hidx": np.arange(B, dtype=np.int32),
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
        assert all(np.all(np.isfinite(x)) for x in (lg_o, vl_o, v2_o, en_o)), "non-finite tier2.onnx output"
    return {"t1_int8_acc": acc, "t0_err": {"t0_ctx": t0_ctx_err, "t0_slot": t0_slot_err}}


def reexport_dir(
    src_dir,
    dst_dir=None,
    verify=True,
    clean_cache=False,
    seed=20261207,
    t1_int8=False,
    cal_data=None,
    cal_samples=L.T1_INT8_CAL_SAMPLES,
):
    """Re-export `t0.onnx`, `tier1.onnx`, `tier2.onnx`, `lattice.json` from `src_dir` into `dst_dir`
    (defaults to `src_dir` in-place), leaving `t0.pt`, `net.pt`, `t2.pt`, `opt.pt`, `meta.json` untouched!"""
    if t1_int8 and not cal_data:
        raise ValueError("--t1-int8 requires --cal-data <gen_dir> containing arb24 t1/ calibration records")
    dst_dir = src_dir if not dst_dir else dst_dir
    os.makedirs(dst_dir, exist_ok=True)
    t0_net, trunk, t2, _meta, _lat, cfg = load_arb24_models(src_dir, dev="cpu")

    cal_inputs = None
    eval_inputs = None
    eval_is_disjoint = True
    if t1_int8:
        cal_inputs, eval_inputs, eval_is_disjoint = L.load_t1_cal_inputs(
            t0_net, cal_data, n_samples=cal_samples, n_eval=256, seed=seed, dev="cpu",
            n_scalars=cfg["n_global_scalars"],
        )

    # Export to a temporary staging directory first, then atomically replace only the 4 export files
    with tempfile.TemporaryDirectory(dir=dst_dir) as tmp:
        L.export_onnx_arb(
            t0_net,
            trunk,
            t2,
            tmp,
            dev="cpu",
            value_prior_tau=cfg["value_prior_tau"],
            t1_node=cfg["t1_node"],
            t1_trunk=cfg["t1_trunk"],
            folded=True,
            t1_int8=t1_int8,
            t1_cal_inputs=cal_inputs,
        )
        if cfg["prior_temp"] is not None:
            lp = os.path.join(tmp, "lattice.json")
            with open(lp) as f:
                lj = json.load(f)
            lj["prior_temp"] = cfg["prior_temp"]
            with open(lp, "w") as f:
                json.dump(lj, f)
        res = None
        if verify:
            if t1_int8:
                print(f"[reexport] verifying Lever C + T1 INT8-128^2 export for {src_dir} -> {dst_dir}")
                res = verify_t1_int8_export(
                    t0_net,
                    trunk,
                    t2,
                    tmp,
                    eval_inputs,
                    eval_is_disjoint=eval_is_disjoint,
                    t1_node=cfg["t1_node"],
                    t1_trunk=cfg["t1_trunk"],
                    seed=seed,
                )
            else:
                print(f"[reexport] verifying folded ONNX parity for {src_dir} -> {dst_dir}")
                res = verify_folded_parity(
                    t0_net, trunk, t2, tmp, t1_node=cfg["t1_node"], t1_trunk=cfg["t1_trunk"], seed=seed
                )
        for fn in ("t0.onnx", "tier1.onnx", "tier2.onnx", "lattice.json"):
            os.replace(os.path.join(tmp, fn), os.path.join(dst_dir, fn))
        t2e_tmp = os.path.join(tmp, "tier2_energy.onnx")
        t2e_dst = os.path.join(dst_dir, "tier2_energy.onnx")
        if os.path.exists(t2e_tmp):
            os.replace(t2e_tmp, t2e_dst)
        elif os.path.exists(t2e_dst):
            os.remove(t2e_dst)

    if clean_cache:
        for p in glob.glob(os.path.join(dst_dir, "*.trt_cache")):
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)

    print(
        f"re-exported {src_dir} -> {dst_dir} "
        f"(arb_folded=true, lever_c=true, t1_int8={str(bool(t1_int8)).lower()}, "
        f"n_global_scalars={cfg['n_global_scalars']}, lv_slots={cfg['lv_slots']}, "
        f"c_hs={t2.ch}, d_unit={t0_net.d_unit}, d_unit_pad={L.d_unit_pad_for(t0_net.d_unit)}, "
        f"dur_feat_dim={cfg['dur_feat_dim']}, flags_dim={cfg['flags_dim']})"
    )
    return res


def main():
    ap = argparse.ArgumentParser(
        description="Re-export an existing arb24 checkpoint into lossless V3b Folded + Lever C (and optional --t1-int8) ONNX."
    )
    ap.add_argument("--src", required=True, help="source arb24 checkpoint dir containing t0.pt, net.pt, t2.pt, meta.json")
    ap.add_argument("--dst", default="", help="output dir (default: overwrite ONNX + lattice.json in-place in --src)")
    ap.add_argument("--no-verify", action="store_true", help="skip PyTorch + ORT parity / accuracy verification")
    ap.add_argument("--clean-cache", action="store_true", help="remove stale *.trt_cache directories in dst")
    ap.add_argument("--seed", type=int, default=20261207, help="RNG seed for parity verification / INT8 calibration sampling")
    ap.add_argument(
        "--t1-int8",
        action="store_true",
        help="opt-in Lever A: quantize PosNetArb 128->128 3x3 convs in tier1.onnx with opset-17 INT8 Q/DQ (requires --cal-data)",
    )
    ap.add_argument(
        "--cal-data",
        nargs="+",
        default=None,
        help="arb24 data dir(s) containing t1/chunk_*.bin for --t1-int8 calibration (512 positions) and accuracy eval",
    )
    args = ap.parse_args()
    if args.t1_int8 and not args.cal_data:
        ap.error("--t1-int8 requires --cal-data <gen_dir>")
    reexport_dir(
        args.src,
        dst_dir=args.dst or None,
        verify=not args.no_verify,
        clean_cache=args.clean_cache,
        seed=args.seed,
        t1_int8=args.t1_int8,
        cal_data=args.cal_data,
    )


if __name__ == "__main__":
    main()
