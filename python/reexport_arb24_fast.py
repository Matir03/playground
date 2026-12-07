#!/usr/bin/env python3
"""Re-export an existing `arb24` checkpoint (`t0.pt`, `net.pt`, `t2.pt`, `meta.json`) into the
lossless `V3b` Folded + UltraSparse ONNX format (`t0.onnx`, `tier1.onnx`, `tier2.onnx`, `lattice.json`)
without touching any `.pt`, `opt.pt`, or `meta.json` files, and verify exact numerical parity
against the original `Tier1ExportArb` / `Tier2ExportArb`!

Usage:
  CUDA_VISIBLE_DEVICES="" MINIONS_N=10 python3 python/reexport_arb24_fast.py \
      --src data/models/minions/board10/nets/gen557 [--dst /tmp/out] [--no-verify]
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
    gpool = bool(meta.get("gpool", any(".gpool." in k for k in t2_sd)))
    gpool_se = bool(meta.get("gpool_se", any(".gpool_se." in k for k in t2_sd)))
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

    t0_net = L.RosterT0Net().to(dev)
    t0_net.load_state_dict(t0_sd, strict=True)
    t0_net.eval()

    net1 = L.build_t1_arb(t1_arch, hex_planes=hex_planes, rich_head=t1_rich_head, pos_tf=pos_tf).to(dev)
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
    ).to(dev)
    t2.load_state_dict(t2_sd, strict=True)
    t2.eval()

    cfg = {
        "t1_node": t1_node,
        "t1_trunk": t1_trunk,
        "value_prior_tau": float(lat.get("value_prior_tau", meta.get("value_prior_tau", 0.0))),
        "prior_temp": lat.get("prior_temp", meta.get("prior_temp", None)),
    }
    return t0_net, trunk, t2, meta, lat, cfg


def _build_parity_batch(rng, batch=8):
    """Build a realistic arb24 batch covering ALL kid slot families:
    Fates (0..2), Moves (3..39, both in-bounds and out-of-bounds from corner/edge cells),
    Spawn-skip/Zombie (40..41), Spawns (42..65), Exile (66), plus padded dummy kids."""
    B = int(batch)
    rs = np.zeros((B, L.MAX_ROSTER_SLOTS, L.ROSTER_STATIC_DIM), dtype=np.float32)
    for b in range(B):
        n_occ = int(rng.integers(6, 14))
        occ = rng.choice(L.MAX_ROSTER_SLOTS, size=n_occ, replace=False)
        rs[b, occ, 0] = 1.0
        rs[b, occ, 1:L.D_UNIT] = rng.uniform(0.0, 0.8, size=(n_occ, L.D_UNIT - 1)).astype(np.float32)
        rs[b, occ, L.D_UNIT:] = rng.integers(0, 2, size=(n_occ, 2)).astype(np.float32)
    rtbl = rs[:, :, :L.D_UNIT].copy()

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
    rscal = rng.uniform(0.0, 0.8, size=(B, L.N_GLOBAL_SCALARS)).astype(np.float32)
    rscal[:, 9:12] = 0.0
    nscal = rng.uniform(0.0, 0.8, size=(B, L.N_GLOBAL_SCALARS)).astype(np.float32)

    # Exhaustively cover every slot 0..66 across corner (0), edge (9), interior (44), far corner (99)
    kid_list = []
    probe_cells = (0, 9, 44, 99)
    for row in range(B):
        for ci, cell in enumerate(probe_cells):
            if (row + ci) % 2 == 0:
                for slot in range(L.LV_SLOTS_ARB):
                    kid_list.append(row * SL.CELLS * L.LV_SLOTS_ARB + cell * L.LV_SLOTS_ARB + slot)
    # Plus random kids
    kid_rand = rng.integers(0, B * SL.CELLS * L.LV_SLOTS_ARB, size=(B * 24,), dtype=np.int32)
    kid = np.concatenate([np.array(kid_list, dtype=np.int32), kid_rand])
    return {
        "roster_static": rs,
        "rtbl": rtbl,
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
    for fn in ("t0.onnx", "tier1.onnx", "tier2.onnx"):
        m = onnx.load(os.path.join(folded_dir, fn))
        ops = {n.op_type for n in m.graph.node}
        for forbidden in FORBIDDEN_TRT10_OPS:
            assert forbidden not in ops, f"{fn} contains forbidden TRT-10 op {forbidden}"

    rng = np.random.default_rng(seed)
    case = _build_parity_batch(rng, batch=batch)
    B = batch
    K_real = len(case["kid"])
    K_pad = 16

    rs_t = torch.from_numpy(case["roster_static"])
    rtbl_t = torch.from_numpy(case["rtbl"])
    rboard_t = torch.from_numpy(case["rboard"])
    rterr_t = torch.from_numpy(case["rterr"])
    rreinf_t = torch.from_numpy(case["rreinf"])
    rscal_t = torch.from_numpy(case["rscal"])
    nfinal_t = torch.from_numpy(case["nfinal"])
    nflags_t = torch.from_numpy(case["nflags"])
    nreinf_t = torch.from_numpy(case["nreinf"])
    nscal_t = torch.from_numpy(case["nscal"])
    kid_t = torch.from_numpy(case["kid"])
    hidx_t = torch.arange(B, dtype=torch.int32)

    # Sparse kid inputs + K_pad all-zero dummy padded kids appended at the end
    k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask = L.pack_arb_sparse_kids(case["kid"])
    k_slot_p = np.concatenate([k_slot, np.zeros(K_pad, dtype=np.int32)])
    k_src_p = np.concatenate([k_src, np.zeros(K_pad, dtype=np.int32)])
    k_dst_p = np.concatenate([k_dst, np.zeros(K_pad, dtype=np.int32)])
    k_mv_scale_p = np.concatenate([k_mv_scale, np.zeros(K_pad, dtype=np.float32)])
    k_sp_idx_p = np.concatenate([k_sp_idx, np.zeros(K_pad, dtype=np.int32)])
    k_sp_mask_p = np.concatenate([k_sp_mask, np.zeros(K_pad, dtype=np.float32)])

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
    fold_t2 = L.Tier2ExportArbFolded(t2, folded=f_w).eval()

    with torch.no_grad():
        t0_ctx_ref, t0_slot_ref = t0_net(rs_t)
        # Reference in pure FP32 (without fp16 truncation of h)
        if t1_trunk:
            h_ref_f32, v1_raw = trunk(rboard_t, rterr_t, rscal_t, rreinf_t, rtbl_t, t0_ctx_ref)
            v1_ref = torch.sigmoid(v1_raw)
        else:
            h_ref_f32, b28, rstat = trunk.forward_trunk_with_base(rboard_t, rterr_t, rscal_t, rreinf_t, rtbl_t, t0_ctx_ref)
            v_n, v_p = t2.forward_root_from_base(h_ref_f32, b28, rstat, rscal_t, rreinf_t, t0_ctx_ref)
            v1_ref = torch.sigmoid(v_n if t1_node else v_p)
        lg_ref, vl_ref, v2_ref, en_ref = orig_t2(
            h_ref_f32, hidx_t, rboard_t, rterr_t, rtbl_t, t0_ctx_ref, t0_slot_ref,
            nfinal_t, nflags_t, nreinf_t, nscal_t, kid_t,
        )

        # Folded in pure FP32
        t0c_f, t0s_f, rf48_f, rr48_f, rtbl16_f, rsfc_f, rstb_f = fold_t0_f32(rs_t)
        v1_f, yh_f = fold_t1_f32(rboard_t, rterr_t, rscal_t, rreinf_t, rtbl_t, t0c_f)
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
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]

    sess_t0_f = ort.InferenceSession(os.path.join(folded_dir, "t0.onnx"), so, providers=providers)
    sess_t1_f = ort.InferenceSession(os.path.join(folded_dir, "tier1.onnx"), so, providers=providers)
    sess_t2_f = ort.InferenceSession(os.path.join(folded_dir, "tier2.onnx"), so, providers=providers)

    hidx_np = np.arange(B, dtype=np.int32)
    t0c_o, t0s_o, rf48_o, rr48_o, rtbl16_o, rsfc_o, rstb_o = sess_t0_f.run(
        None, {"roster_static": case["roster_static"]}
    )
    v1_o, yh_o = sess_t1_f.run(
        None,
        {
            "rboard": case["rboard"],
            "rterr": case["rterr"],
            "rscal": case["rscal"],
            "rreinf": case["rreinf"],
            "rtbl": case["rtbl"],
            "rt0_ctx": t0c_o,
        },
    )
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
        v1_u, h_u = sess_t1_u.run(
            None,
            {
                "rboard": case["rboard"],
                "rterr": case["rterr"],
                "rscal": case["rscal"],
                "rreinf": case["rreinf"],
                "rtbl": case["rtbl"],
                "rt0_ctx": t0c_u,
            },
        )
        lg_u, vl_u, v2_u, en_u = sess_t2_u.run(
            None,
            {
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
            },
        )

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


def reexport_dir(src_dir, dst_dir=None, verify=True, clean_cache=False, seed=20261207):
    """Re-export `t0.onnx`, `tier1.onnx`, `tier2.onnx`, `lattice.json` from `src_dir` into `dst_dir`
    (defaults to `src_dir` in-place), leaving `t0.pt`, `net.pt`, `t2.pt`, `opt.pt`, `meta.json` untouched!"""
    dst_dir = src_dir if not dst_dir else dst_dir
    os.makedirs(dst_dir, exist_ok=True)
    t0_net, trunk, t2, _meta, _lat, cfg = load_arb24_models(src_dir, dev="cpu")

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
            print(f"[reexport] verifying folded ONNX parity for {src_dir} -> {dst_dir}")
            res = verify_folded_parity(
                t0_net, trunk, t2, tmp, t1_node=cfg["t1_node"], t1_trunk=cfg["t1_trunk"], seed=seed
            )
        for fn in ("t0.onnx", "tier1.onnx", "tier2.onnx", "lattice.json"):
            os.replace(os.path.join(tmp, fn), os.path.join(dst_dir, fn))

    if clean_cache:
        for p in glob.glob(os.path.join(dst_dir, "*.trt_cache")):
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)

    print(f"re-exported {src_dir} -> {dst_dir} (arb_folded=true, c_hs={t2.ch}, d_unit_pad={L.D_UNIT_PAD})")
    return res


def main():
    ap = argparse.ArgumentParser(
        description="Re-export an existing arb24 checkpoint into lossless V3b Folded + UltraSparse ONNX."
    )
    ap.add_argument("--src", required=True, help="source arb24 checkpoint dir containing t0.pt, net.pt, t2.pt, meta.json")
    ap.add_argument("--dst", default="", help="output dir (default: overwrite ONNX + lattice.json in-place in --src)")
    ap.add_argument("--no-verify", action="store_true", help="skip PyTorch + ORT parity verification")
    ap.add_argument("--clean-cache", action="store_true", help="remove stale *.trt_cache directories in dst")
    ap.add_argument("--seed", type=int, default=20261207, help="RNG seed for parity verification")
    args = ap.parse_args()
    reexport_dir(args.src, dst_dir=args.dst or None, verify=not args.no_verify, clean_cache=args.clean_cache, seed=args.seed)


if __name__ == "__main__":
    main()
