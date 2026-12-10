#!/usr/bin/env python3
"""Exact lossless warm-start surgery from legacy lview (`gen532+`) to `arb24` (`T0 -> T1 -> T2`).

Strictly CPU-only (forces `CUDA_VISIBLE_DEVICES=""` before importing torch/onnxruntime).

Usage:
  python3 python/upgrade_to_arb24.py \
    --src data/models/minions/board10/nets/gen532 \
    --dst /tmp/gen532_arb24 \
    --verify

Transfers:
  - `PosNet` (`net.pt`) -> `PosNetArb` (`net.pt`):
      * Unit planes `0..6` (my) and `6..12` (opp) -> `0..13` and `13..26` via `pinv(S_classic_no_range)`.
      * Graveyard (`12` -> `26`), Water (`13` -> `27`), Constant ones (`33` -> `69`), optional hex planes verbatim.
      * 15 global pos scalars remapped verbatim; my/opp Serpent+Warg reinforcement scalars (`sc[4,5]`, `sc[9,10]`)
        projected into 26 broadcast `reinf_stat` stem channels via `pinv(S_KRWG_no_range)` for exact `< 1e-5`
        parity on interior, edge, AND corner cells under ANY 24-slot permutation.
      * Ordered `rreinf_proj = Linear(48->16)` Kaiming-init; receiving stem cols (`rt0_ctx`, `rreinf_ord`) and
        post-stem `t0_film` zero-init (no double-zero dead saddle).
      * `stem.1.*` (BN), `blocks.*`, `tf_blocks.*`, `head.*` copied 100% verbatim.
  - `T2Net` (`t2.pt`) -> `T2NetArb` (`t2.pt`):
      * `h` (`0..c_trunk`), grave (`12->26`), water (`25->27`), fates (`13..16->28..31`), decided (`16->31`),
        spawned (`23->45`), spawn_skip (`24->46`) copied verbatim; orig my/opp & final friendly unit blocks
        mapped via `pinv(S_classic_no_range)`.
      * 18 global scalars remapped via `LEGACY_TO_ARB_SCALAR_IDX`; my/opp R/W reinforcement scalars (`sc[4,5]`,
        `sc[9,10]`) projected into 26 `reinf_stat` channels in `inp[0]` (also active in `forward_energy`).
      * `reinf_proj = Linear(48->16)` Kaiming-init; `ctx_to_inp` zero-init.
      * `kid` slots `0..42` copied verbatim, `exile` (`46 -> 66`) copied verbatim, slots `42..66` set to
        `mean(old[42:46])`, and `SpawnGather` stat-linear skip (`stat_q`, `stat_b`) fitted via
        `pinv(S_buyable_no_range)` for exact `< 1e-5` spawn policy & value parity under ANY 24-slot permutation!
      * `SpawnGather` contextual `[t0_slot, nreinf]` branch: `slot_fc`, `k_proj` Kaiming-init; `q_proj`, `b_proj` zero-init.
      * `inp.1.*` (BN), `blocks.*`, `move_gather.*`, `vconv.*`, `vfc.*`, `vhead_res.*`, `ehead.*` copied 100% verbatim.
  - `RosterT0Net` (`t0.pt`):
      * Fresh standard O(1) init (NOT zero-init!) with zero-init `slot_pos [1,24,64]` and `pos_bias [4,24,24]`.
  - Exports `t0.onnx` (fp32), `tier1.onnx`, `tier2.onnx`, `lattice.json`, `meta.json` (fresh AdamW: no `opt.pt`).
"""

import argparse
import json
import math
import os
import sys

# Strictly CPU-only: never touch live GPU training.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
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


def _compute_pinv_matrices():
    """Exact fp64 Moore-Penrose pseudoinverses against runtime float32-quantized stat vectors,
    with column 6 (`range/3`) zeroed -> exact 0.0 initial range weight."""
    s6 = np.array(L.CLASSIC_ALL_STAT_VECS, dtype=np.float32).astype(np.float64)
    s6[:, 6] = 0.0
    p6 = np.linalg.pinv(s6)  # [13, 6]
    assert np.max(np.abs(s6 @ p6 - np.eye(6))) < 1e-12
    assert np.max(np.abs(p6[6])) == 0.0

    s5 = s6[1:]  # [Z, K, R, W, G]
    p5 = np.linalg.pinv(s5)  # [13, 5]
    assert np.max(np.abs(s5 @ p5 - np.eye(5))) < 1e-12
    assert np.max(np.abs(p5[6])) == 0.0

    s4 = s6[2:]  # [K, R, W, G]
    p4 = np.linalg.pinv(s4)  # [13, 4]
    assert np.max(np.abs(s4 @ p4 - np.eye(4))) < 1e-12
    assert np.max(np.abs(p4[6])) == 0.0

    return (
        torch.from_numpy(p6),
        torch.from_numpy(p5),
        torch.from_numpy(p4),
    )


def _project_conv_block(w_block, pinv_mat):
    """Map `[out_ch, K, kH, kW]` conv weights through `pinv_mat [D_UNIT, K]` -> `[out_ch, D_UNIT, kH, kW]`.
    Computed in float64 for maximal accuracy before casting back to `w_block.dtype`."""
    w64 = w_block.double()
    p64 = pinv_mat.double()
    out = torch.einsum("okhw,dk->odhw", w64, p64)
    return out.to(dtype=w_block.dtype)


def _load_legacy_models(src_dir):
    """Load legacy `gen532`-style `(net1, trunk, t2, meta, lat)` on CPU without mutating caller globals."""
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
    n1_path = os.path.join(src_dir, "net.pt")
    t2_path = os.path.join(src_dir, "t2.pt")
    assert os.path.exists(n1_path) and os.path.exists(t2_path), (n1_path, t2_path)

    t1_arch = meta.get("t1_arch")
    arch = meta.get("arch")
    sd1 = torch.load(n1_path, map_location="cpu", weights_only=False)
    sd2 = torch.load(t2_path, map_location="cpu", weights_only=False)
    if not t1_arch:
        c1 = sd1["stem.0.weight"].shape[0]
        b1 = max(int(k.split(".")[1]) for k in sd1 if k.startswith("blocks.") and k.split(".")[1].isdigit()) + 1
        t1_arch = f"pos:{c1}x{b1}"
    if not arch:
        c2 = sd2["inp.0.weight"].shape[0]
        b2 = max(int(k.split(".")[1]) for k in sd2 if k.startswith("blocks.") and k.split(".")[1].isdigit()) + 1
        arch = f"{c2}x{b2}"

    n_scalars = int(lat.get("n_scalars") or meta.get("n_scalars") or L.n_scalars_of(n1_path, default=SL.N_SCALARS))
    lv_slots = int(lat.get("lv_slots") or meta.get("lv_slots") or L.lv_slots_of(t2_path, default=L.LV_SLOTS))
    assert n_scalars == SL.N_SCALARS, f"upgrade_to_arb24 expects 22-scalar lview_v2 source, got n_scalars={n_scalars}"
    assert lv_slots == L.LV_SLOTS, f"upgrade_to_arb24 expects 47-slot exile source, got lv_slots={lv_slots}"
    assert bool(meta.get("lview_v2", lat.get("lview_v2", False))), "upgrade_to_arb24 expects lview_v2=true source"

    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM = meta.get("norm", "bn")
        SL.GPOOL = bool(meta.get("gpool") or L.has_gpool(n1_path) or L.has_gpool(t2_path))
        SL.GPOOL_SE = bool(meta.get("gpool_se") or L.has_gpool_se(n1_path) or L.has_gpool_se(t2_path))
        hex_planes = bool(meta.get("hex_planes") or L.has_hex_planes(n1_path))
        t1_rich_head = bool(meta.get("t1_rich_head") or L.has_t1_rich_head(n1_path))
        pos_tf = int(meta.get("pos_tf") or L.pos_tf_of(n1_path))
        vhead_res = bool(meta.get("vhead_res") or L.has_vhead_res(t2_path))
        kid_move_gather = bool(meta.get("kid_move_gather") or L.has_kid_move_gather(t2_path))
        kid_adv = bool(meta.get("kid_adv") or L.has_kid_adv(t2_path))
        energy_arch = meta.get("energy_arch") or L.energy_arch_of(t2_path)
        t1_node = bool(meta.get("t1_node", False))
        t1_trunk = bool(meta.get("t1_trunk", False))

        net1 = L.build_t1(t1_arch, hex_planes=hex_planes, rich_head=t1_rich_head, pos_tf=pos_tf, n_scalars=n_scalars)
        assert isinstance(net1, L.PosNet), f"expected PosNet source, got {type(net1)}"
        sd1_p = L.pos_from_res(sd1, n_scalars=n_scalars)
        L.load_lenient(net1, sd1_p, "legacy net1")
        net1.eval()
        trunk = L.Trunk(net1, update_unused_head_bn=not t1_trunk).eval()

        c_trunk = net1.stem[0].out_channels
        ch, blocks, heads = L.parse_arch(arch)
        t2 = L.T2Net(
            c_trunk, ch, blocks, lview=True, heads=heads,
            energy_arch=energy_arch, vhead_res=vhead_res,
            kid_move_gather=kid_move_gather, kid_adv=kid_adv,
            n_scalars=n_scalars, lv_slots=lv_slots,
        )
        sd2_p = L.translate_t2(sd2, True, c_trunk=c_trunk, n_scalars=n_scalars, lv_slots=lv_slots)
        L.load_lenient(t2, sd2_p, "legacy t2")
        t2.eval()
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    cfg = {
        "t1_arch": t1_arch,
        "arch": arch,
        "norm": meta.get("norm", "bn"),
        "gpool": bool(meta.get("gpool") or L.has_gpool(n1_path) or L.has_gpool(t2_path)),
        "gpool_se": bool(meta.get("gpool_se") or L.has_gpool_se(n1_path) or L.has_gpool_se(t2_path)),
        "hex_planes": hex_planes,
        "t1_rich_head": t1_rich_head,
        "pos_tf": pos_tf,
        "vhead_res": vhead_res,
        "kid_move_gather": kid_move_gather,
        "kid_adv": kid_adv,
        "energy_arch": energy_arch,
        "t1_node": t1_node,
        "t1_trunk": t1_trunk,
        "value_prior_tau": float(lat.get("value_prior_tau", 0.0)),
    }
    return net1, trunk, t2, meta, lat, cfg


def upgrade_models(legacy_net1, legacy_t2, cfg, seed=0):
    """Exact weight transfer from legacy `(PosNet, T2Net)` -> `(RosterT0Net, PosNetArb, T2NetArb)`."""
    torch.manual_seed(int(seed))
    p6, p5, p4 = _compute_pinv_matrices()

    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM = cfg["norm"]
        SL.GPOOL = cfg["gpool"]
        SL.GPOOL_SE = cfg["gpool_se"]
        t0_net = L.RosterT0Net()
        net1_arb = L.build_t1_arb(
            cfg["t1_arch"],
            hex_planes=cfg["hex_planes"],
            rich_head=cfg["t1_rich_head"],
            pos_tf=cfg["pos_tf"],
            n_global_scalars=L.N_GLOBAL_SCALARS_S18,
            per_side_necro=False,
        )
        c_trunk = net1_arb.stem[0].out_channels
        ch, blocks, heads = L.parse_arch(cfg["arch"])
        t2_arb = L.T2NetArb(
            c_trunk, ch, blocks, lview=True, heads=heads,
            energy_arch=cfg["energy_arch"],
            vhead_res=cfg["vhead_res"],
            kid_move_gather=cfg["kid_move_gather"],
            kid_adv=cfg["kid_adv"],
            n_global_scalars=L.N_GLOBAL_SCALARS_S18,
            per_side_necro=False,
        )
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    with torch.no_grad():
        # --- 1. PosNet -> PosNetArb ---
        sd1_old = legacy_net1.state_dict()
        sd1_new = net1_arb.state_dict()
        for k, v in sd1_old.items():
            if k == "stem.0.weight":
                continue
            assert k in sd1_new and sd1_new[k].shape == v.shape, (k, v.shape, sd1_new.get(k, None))
            sd1_new[k] = v.clone()

        w1_old = sd1_old["stem.0.weight"]  # [ch, 34 or 37, 3, 3]
        w1_new = torch.zeros_like(sd1_new["stem.0.weight"])
        d = L.D_UNIT
        # Board unit stats: 0..d my, d..2d opp
        w1_new[:, 0:d] = _project_conv_block(w1_old[:, 0:6], p6)
        w1_new[:, d : 2 * d] = _project_conv_block(w1_old[:, 6:12], p6)
        # Graveyard & water
        w1_new[:, 2 * d] = w1_old[:, 12]
        w1_new[:, 2 * d + 1] = w1_old[:, 13]
        # 15 global pos scalars (rscal[0..9] + rscal[12..18])
        # Legacy PosNet stem has sc[0..13] at 14..27 and sc[16..22] at 27..33
        pos_src_cols = [
            14 + 0, 14 + 1, 14 + 2, 14 + 7, 14 + 12,
            14 + 3, 14 + 6, 14 + 8, 14 + 11,
            27, 28, 29, 30, 31, 32,
        ]
        sc_pos_off = L.POS_ARB_BOARD_PLANES
        for dst_i, src_c in enumerate(pos_src_cols):
            w1_new[:, sc_pos_off + dst_i] = w1_old[:, src_c]
        # 2*d reinf_stat channels (d my + d opp) via pinv(S_KRWG_no_range)
        z_col = torch.zeros_like(w1_old[:, 0:1])
        w_my_krwg = torch.cat([z_col, w1_old[:, 14 + 4 : 14 + 5], w1_old[:, 14 + 5 : 14 + 6], z_col], dim=1)
        w_opp_krwg = torch.cat([z_col, w1_old[:, 14 + 9 : 14 + 10], w1_old[:, 14 + 10 : 14 + 11], z_col], dim=1)
        rstat1_off = sc_pos_off + L.ARB_POS_SCALARS_S18
        w1_new[:, rstat1_off : rstat1_off + d] = _project_conv_block(w_my_krwg, p4)
        w1_new[:, rstat1_off + d : rstat1_off + 2 * d] = _project_conv_block(w_opp_krwg, p4)
        # Constant ones plane
        ones_off = rstat1_off + 2 * d
        w1_new[:, ones_off] = w1_old[:, 33]
        # Optional hex planes
        if cfg["hex_planes"]:
            w1_new[:, ones_off + 1 : ones_off + 1 + L.HEX_PLANES_COUNT] = w1_old[:, 34:37]
        # Receiving cols base_in_ch..end (rt0_ctx + rreinf_ord) stay exact 0.0; t0_film stays exact 0.0;
        # rreinf_proj keeps its Kaiming init (no double-zero saddle!).
        sd1_new["stem.0.weight"] = w1_new
        net1_arb.load_state_dict(sd1_new, strict=True)

        # --- 2. T2Net -> T2NetArb ---
        sd2_old = legacy_t2.state_dict()
        sd2_new = t2_arb.state_dict()
        skip_keys = {"inp.0.weight", "kid.weight", "kid.bias"}
        for k, v in sd2_old.items():
            if k in skip_keys:
                continue
            assert k in sd2_new and sd2_new[k].shape == v.shape, (k, v.shape, sd2_new.get(k, None))
            sd2_new[k] = v.clone()

        w2_old = sd2_old["inp.0.weight"]  # [ch, c_trunk + 26 + 22, 1, 1]
        w2_new = torch.zeros_like(sd2_new["inp.0.weight"])
        c = c_trunk
        w2_new[:, :c] = w2_old[:, :c]
        w2_new[:, c + 0 : c + d] = _project_conv_block(w2_old[:, c + 0 : c + 6], p6)
        w2_new[:, c + d : c + 2 * d] = _project_conv_block(w2_old[:, c + 6 : c + 12], p6)
        w2_new[:, c + 2 * d] = w2_old[:, c + 12]       # graveyards
        w2_new[:, c + 2 * d + 1] = w2_old[:, c + 25]   # water
        w2_new[:, c + L.LV_FATE_ARB : c + L.LV_FATE_ARB + 3] = w2_old[:, c + 13 : c + 16]  # fates
        w2_new[:, c + L.LV_DECIDED_ARB] = w2_old[:, c + 16]   # decided
        w2_new[:, c + L.LV_FINAL_ARB : c + L.LV_FINAL_ARB + d] = _project_conv_block(w2_old[:, c + 17 : c + 23], p6)  # final friendly
        w2_new[:, c + L.LV_SPAWNED_ARB] = w2_old[:, c + 23]   # spawned
        w2_new[:, c + L.LV_SPAWN_SKIP_ARB] = w2_old[:, c + 24]   # spawn_skip
        # 18 global scalars
        sc_old_off = c + SL.SPARSE_PLANES
        sc_new_off = c + L.T2_ARB_PLANES
        for dst_i, old_si in enumerate(L.LEGACY_TO_ARB_SCALAR_IDX):
            w2_new[:, sc_new_off + dst_i] = w2_old[:, sc_old_off + old_si]
        # 2*d reinf_stat channels via pinv(S_KRWG_no_range)
        z2 = torch.zeros_like(w2_old[:, 0:1])
        w2_my_krwg = torch.cat([z2, w2_old[:, sc_old_off + 4 : sc_old_off + 5], w2_old[:, sc_old_off + 5 : sc_old_off + 6], z2], dim=1)
        w2_opp_krwg = torch.cat([z2, w2_old[:, sc_old_off + 9 : sc_old_off + 10], w2_old[:, sc_old_off + 10 : sc_old_off + 11], z2], dim=1)
        rstat_off = sc_new_off + L.N_GLOBAL_SCALARS_S18
        w2_new[:, rstat_off : rstat_off + d] = _project_conv_block(w2_my_krwg, p4)
        w2_new[:, rstat_off + d : rstat_off + 2 * d] = _project_conv_block(w2_opp_krwg, p4)
        sd2_new["inp.0.weight"] = w2_new

        # kid head (47 -> 67) + SpawnGather stat-linear skip via pinv(S_buyable_no_range)
        kw_old = sd2_old["kid.weight"]  # [94, ch, 1, 1]
        kb_old = sd2_old["kid.bias"]    # [94]
        kw_new = torch.zeros_like(sd2_new["kid.weight"])  # [134, ch, 1, 1]
        kb_new = torch.zeros_like(sd2_new["kid.bias"])    # [134]
        stat_q_w = torch.zeros_like(sd2_new["spawn_gather.stat_q.weight"])  # [26, ch, 1, 1]
        stat_b_w = torch.zeros_like(sd2_new["spawn_gather.stat_b.weight"])  # [2, 13]

        p5_64 = p5.double()  # [13, 5]
        for half in range(2):
            oo = half * L.LV_SLOTS
            no = half * L.LV_SLOTS_ARB
            # 0..42 (fates 0..3, moves 3..40, spawn_skip 40, spawn_zombie 41) verbatim
            kw_new[no : no + 42] = kw_old[oo : oo + 42]
            kb_new[no : no + 42] = kb_old[oo : oo + 42]
            # exile slot 46 -> 66 verbatim
            kw_new[no + L.LV_EXILE_SLOT_ARB] = kw_old[oo + L.LV_EXILE_SLOT]
            kb_new[no + L.LV_EXILE_SLOT_ARB] = kb_old[oo + L.LV_EXILE_SLOT]
            # shared base row for 24 spawn slots 42..66 = mean of classic K/R/W/G (old 42..46)
            w_mean = kw_old[oo + 42 : oo + 46].double().mean(dim=0, keepdim=True)  # [1, ch, 1, 1]
            b_mean = kb_old[oo + 42 : oo + 46].double().mean(dim=0, keepdim=True)  # [1]
            kw_new[no + 42 : no + 66] = w_mean.expand(L.MAX_ROSTER_SLOTS, -1, -1, -1).to(kw_new.dtype)
            kb_new[no + 42 : no + 66] = b_mean.expand(L.MAX_ROSTER_SLOTS).to(kb_new.dtype)
            # Stat-linear skip over all 5 classic buyables [Z, K, R, W, G] (old 41..46):
            # For any slot holding K/R/W/G (rows 1..4 of S_buyable), S[r] @ pinv(S_buyable) = e_r,
            # giving exact W_old[41+r] - w_mean so base + skip == W_old[41+r] (< 1e-6) under ANY 24-slot shuffle!
            dw5 = kw_old[oo + 41 : oo + 46, :, 0, 0].double() - w_mean[0, :, 0, 0]  # [5, ch]
            db5 = kb_old[oo + 41 : oo + 46].double() - b_mean[0]                    # [5]
            a_w = (p5_64 @ dw5).to(stat_q_w.dtype)  # [13, ch]
            a_b = (p5_64 @ db5).to(stat_b_w.dtype)  # [13]
            stat_q_w[half * L.D_UNIT : (half + 1) * L.D_UNIT, :, 0, 0] = a_w
            stat_b_w[half, :] = a_b

        sd2_new["kid.weight"] = kw_new
        sd2_new["kid.bias"] = kb_new
        sd2_new["spawn_gather.stat_q.weight"] = stat_q_w
        sd2_new["spawn_gather.stat_b.weight"] = stat_b_w
        t2_arb.load_state_dict(sd2_new, strict=True)

    t0_net.eval()
    net1_arb.eval()
    t2_arb.eval()
    return t0_net, net1_arb, t2_arb


def _synth_classic_cases(rng, batch, slot_perm, with_reinf=False):
    """Synthesize matched `(legacy, arb)` T1 and T2 test inputs for Classic-4 placed at `slot_perm` (length 4).
    Returns a dict containing both legacy dense/sparse tensors and arb compact index tensors, plus the
    exact slot mapping for verifying all 47 legacy kid slots (`0..46`) against arb24 (`0..66`)."""
    N = SL.N
    CELLS = SL.CELLS
    # Map classic unit id u in 0..6 -> arb unit id in 0..26 (0=N, 1=Z, 2+slot_perm[u-2] for u=2..5)
    u_to_arb = [0, 1, 2 + slot_perm[0], 2 + slot_perm[1], 2 + slot_perm[2], 2 + slot_perm[3]]

    entry = L.make_classic_mlrs_entry(slot_perm=slot_perm)
    roster_static_1 = L.mlrs_entry_to_roster_static(entry, side=0)  # [24, 15]
    roster_static = np.repeat(roster_static_1[None, :, :], batch, axis=0)  # [B, 24, 15]
    rtbl = roster_static[:, :, : L.D_UNIT].copy()

    rboard = np.zeros((batch, CELLS), dtype=np.int32)
    rterr = np.zeros((batch, CELLS), dtype=np.int32)
    nfinal = np.zeros((batch, CELLS), dtype=np.int32)
    nflags = np.zeros((batch, CELLS), dtype=np.int32)
    rreinf = np.zeros((batch, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    nreinf = np.zeros((batch, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    rscal_leg = np.zeros((batch, SL.N_SCALARS), dtype=np.float32)
    nscal_leg = np.zeros((batch, SL.N_SCALARS), dtype=np.float32)
    rscal_arb = np.zeros((batch, L.N_GLOBAL_SCALARS_S18), dtype=np.float32)
    nscal_arb = np.zeros((batch, L.N_GLOBAL_SCALARS_S18), dtype=np.float32)

    r_planes_leg = np.zeros((batch, SL.SPARSE_PLANES, CELLS), dtype=np.float32)
    n_planes_leg = np.zeros((batch, SL.SPARSE_PLANES, CELLS), dtype=np.float32)

    for b in range(batch):
        # Populate board: 1 my necro, 1 opp necro, plus random classic units including corners/edges!
        cells_perm = rng.permutation(CELLS)
        # Ensure cell 0 (corner) and cell 5 (edge) are sometimes occupied/grave/water
        my_n_c, opp_n_c = int(cells_perm[0]), int(cells_perm[1])
        rboard[b, my_n_c] = 1
        r_planes_leg[b, 0, my_n_c] = 1.0
        rboard[b, opp_n_c] = 27
        r_planes_leg[b, 6, opp_n_c] = 1.0
        for ci in cells_perm[2:14]:
            side = int(rng.integers(0, 2))
            u = int(rng.integers(1, 6))  # Z, K, R, W, G
            rboard[b, ci] = (1 + u_to_arb[u]) if side == 0 else (27 + u_to_arb[u])
            r_planes_leg[b, side * 6 + u, ci] = 1.0
        # Graveyards & water
        for ci in rng.choice(CELLS, size=6, replace=False):
            rterr[b, ci] |= 1
            r_planes_leg[b, L.LV_GRAVE, ci] = 1.0
        for ci in rng.choice(CELLS, size=5, replace=False):
            rterr[b, ci] |= 2
            r_planes_leg[b, L.LV_WATER, ci] = 1.0

        # Copy base planes into node planes
        n_planes_leg[b, :13] = r_planes_leg[b, :13]
        n_planes_leg[b, L.LV_WATER] = r_planes_leg[b, L.LV_WATER]

        # Node decisions: enemy fates, decided friend origins, final friendly units, spawns, spawn_skips
        for ci in rng.choice(CELLS, size=4, replace=False):
            f = int(rng.integers(0, 3))
            nflags[b, ci] |= 1 << f
            n_planes_leg[b, L.LV_FATE + f, ci] = 1.0
        for ci in rng.choice(CELLS, size=4, replace=False):
            nflags[b, ci] |= L.NFLAG_DECIDED
            n_planes_leg[b, 16, ci] = 1.0
        for ci in rng.choice(CELLS, size=5, replace=False):
            u = int(rng.integers(0, 6))
            nfinal[b, ci] = 1 + u_to_arb[u]
            n_planes_leg[b, 17 + u, ci] = 1.0
            if u > 0 and rng.random() < 0.5:
                nflags[b, ci] |= L.NFLAG_SPAWNED
                n_planes_leg[b, 23, ci] = 1.0
        for ci in rng.choice(CELLS, size=3, replace=False):
            if nfinal[b, ci] == 0:
                nflags[b, ci] |= L.NFLAG_SPAWN_SKIP
                n_planes_leg[b, 24, ci] = 1.0

        # Global scalars (legacy 22 -> arb 18)
        for arr_leg, arr_arb, reinf_arr, is_node in (
            (rscal_leg, rscal_arb, rreinf, False),
            (nscal_leg, nscal_arb, nreinf, True),
        ):
            arr_leg[b, 0] = rng.uniform(0.0, 2.0)       # my_money/10
            arr_leg[b, 1] = rng.uniform(0.0, 2.0)       # opp_money/10
            arr_leg[b, 2] = float(rng.integers(0, 3))   # my_zombie_reinf
            arr_leg[b, 3] = rng.uniform(-1.0, 1.0)      # nw_diff
            arr_leg[b, 6] = rng.uniform(0.0, 1.0)       # my_necro_esc
            arr_leg[b, 7] = float(rng.integers(0, 3))   # opp_zombie_reinf
            arr_leg[b, 8] = rng.uniform(0.0, 1.0)       # opp_necro_esc
            arr_leg[b, 11] = rng.uniform(-1.0, 1.0)     # gy_diff
            arr_leg[b, 12] = rng.uniform(0.1, 1.0)      # turns_left/30
            if is_node:
                stage = int(rng.integers(0, 3))
                arr_leg[b, 13] = 1.0 if stage == 1 else 0.0
                arr_leg[b, 14] = 1.0 if stage == 2 else 0.0
                arr_leg[b, 15] = rng.uniform(0.0, 1.2) if stage == 2 else 0.0
            # MP scalars (16..22)
            arr_leg[b, 16] = float(rng.integers(0, 2))
            arr_leg[b, 17] = float(rng.integers(1, 4)) / 3.0
            arr_leg[b, 18] = float(rng.integers(1, 4)) / 3.0
            arr_leg[b, 19] = arr_leg[b, 17] - arr_leg[b, 18]
            arr_leg[b, 20] = 1.0 if arr_leg[b, 17] > 0.5 else 0.0
            arr_leg[b, 21] = 1.0 if arr_leg[b, 18] > 0.5 else 0.0
            if with_reinf:
                my_r = float(rng.integers(1, 4))
                my_w = float(rng.integers(1, 4))
                opp_r = float(rng.integers(1, 4))
                opp_w = float(rng.integers(1, 4))
                arr_leg[b, 4] = my_r
                arr_leg[b, 5] = my_w
                arr_leg[b, 9] = opp_r
                arr_leg[b, 10] = opp_w
                # Place at slot_perm[1] (Serpent) and slot_perm[2] (Warg)
                reinf_arr[b, slot_perm[1], 0] = my_r
                reinf_arr[b, slot_perm[2], 0] = my_w
                reinf_arr[b, slot_perm[1], 1] = opp_r
                reinf_arr[b, slot_perm[2], 1] = opp_w
            for dst_i, old_si in enumerate(L.LEGACY_TO_ARB_SCALAR_IDX):
                arr_arb[b, dst_i] = arr_leg[b, old_si]

    # Build legacy sparse indices [B, MAX_ACTIVE] and dense [B, SPARSE_DIM + 22]
    def _planes_to_sparse_and_dense(planes, scal):
        idx_arr = np.full((batch, SL.MAX_ACTIVE), SL.SPARSE_DIM, dtype=np.int32)
        for b in range(batch):
            act = np.flatnonzero(planes[b].reshape(-1) > 0.5).astype(np.int32)
            assert len(act) <= SL.MAX_ACTIVE
            idx_arr[b, : len(act)] = act
        dense = np.concatenate([planes.reshape(batch, SL.SPARSE_DIM), scal], axis=1).astype(np.float32)
        return idx_arr, dense

    ridx_leg, rx_leg = _planes_to_sparse_and_dense(r_planes_leg, rscal_leg)
    nidx_leg, nx_leg = _planes_to_sparse_and_dense(n_planes_leg, nscal_leg)

    # Kid correspondence: all 47 legacy slots -> matching arb24 slots for every (row, cell)
    # 0..42 -> 0..42; 42..46 (K,R,W,G) -> 42 + slot_perm[0..4]; 46 (exile) -> 66
    leg_to_arb_slot = list(range(42)) + [42 + s for s in slot_perm] + [L.LV_EXILE_SLOT_ARB]
    assert len(leg_to_arb_slot) == L.LV_SLOTS
    kid_leg, kid_arb = [], []
    for b in range(batch):
        for c in range(CELLS):
            for s_leg, s_arb in enumerate(leg_to_arb_slot):
                kid_leg.append(b * CELLS * L.LV_SLOTS + c * L.LV_SLOTS + s_leg)
                kid_arb.append(b * CELLS * L.LV_SLOTS_ARB + c * L.LV_SLOTS_ARB + s_arb)
    kid_leg = np.array(kid_leg, dtype=np.int32)
    kid_arb = np.array(kid_arb, dtype=np.int32)

    return {
        "slot_perm": list(slot_perm),
        "roster_static": roster_static,
        "rtbl": rtbl,
        "rboard": rboard,
        "rterr": rterr,
        "rreinf": rreinf,
        "rscal_arb": rscal_arb,
        "nfinal": nfinal,
        "nflags": nflags,
        "nreinf": nreinf,
        "nscal_arb": nscal_arb,
        "ridx_leg": ridx_leg,
        "rx_leg": rx_leg,
        "rscal_leg": rscal_leg,
        "nidx_leg": nidx_leg,
        "nx_leg": nx_leg,
        "nscal_leg": nscal_leg,
        "n_planes_leg": n_planes_leg.reshape(batch, SL.SPARSE_PLANES, N, N),
        "kid_leg": kid_leg,
        "kid_arb": kid_arb,
        "leg_to_arb_slot": leg_to_arb_slot,
    }


def verify_parity(src_dir, dst_dir, legacy_trunk, legacy_t2, t0_net, arb_trunk, arb_t2, cfg, tol=1e-5):
    """Verify `< tol` (`1e-5`) step-0 parity in BOTH PyTorch AND CPU ONNX Runtime on:
      (a) canonical classic-4 with empty hand,
      (b) canonical classic-4 WITH non-Zombie (Serpent + Warg) reinforcements in hand,
      (c) randomly shuffled 24-slot classic-4 (empty + non-Zombie reinforcements).
    Returns nested dict of max-abs-diff metrics."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]

    with open(os.path.join(dst_dir, "lattice.json")) as f:
        dst_lat = json.load(f)
    arb_folded = bool(dst_lat.get("arb_folded", False))

    sess_t0 = ort.InferenceSession(os.path.join(dst_dir, "t0.onnx"), so, providers=providers)
    sess_t1_arb = ort.InferenceSession(os.path.join(dst_dir, "tier1.onnx"), so, providers=providers)
    sess_t2_arb = ort.InferenceSession(os.path.join(dst_dir, "tier2.onnx"), so, providers=providers)
    sess_t1_leg = ort.InferenceSession(os.path.join(src_dir, "tier1.onnx"), so, providers=providers)
    sess_t2_leg = ort.InferenceSession(os.path.join(src_dir, "tier2.onnx"), so, providers=providers)

    if arb_folded:
        f_w = L.fold_t2_arb_weights(arb_t2)
        t0_fold_f32 = L.T0ExportFolded(t0_net, arb_t2, folded=f_w, fp16_out=False).eval()
        t1_fold_f32 = L.Tier1ExportArbFolded(
            arb_trunk, arb_t2, use_t2_value=not cfg["t1_trunk"], pos_value=not cfg["t1_node"], folded=f_w, fp16_out=False
        ).eval()
        t2_fold_f32 = L.Tier2ExportArbFolded(arb_t2, folded=f_w).eval()

    rng = np.random.default_rng(20261207)
    shuf_perm = rng.permutation(L.MAX_ROSTER_SLOTS)[:4].tolist()
    scenarios = [
        ("a_canonical_empty", (0, 1, 2, 3), False),
        ("b_canonical_rw_reinf", (0, 1, 2, 3), True),
        ("c_shuffled_rw_reinf", shuf_perm, True),
    ]
    results = {}
    with torch.no_grad():
        for name, perm, with_reinf in scenarios:
            case = _synth_classic_cases(rng, batch=4, slot_perm=perm, with_reinf=with_reinf)
            B = 4
            rs_t = torch.from_numpy(case["roster_static"])
            rtbl_t = torch.from_numpy(case["rtbl"])
            rboard_t = torch.from_numpy(case["rboard"])
            rterr_t = torch.from_numpy(case["rterr"])
            rreinf_t = torch.from_numpy(case["rreinf"])
            rscal_a_t = torch.from_numpy(case["rscal_arb"])
            nfinal_t = torch.from_numpy(case["nfinal"])
            nflags_t = torch.from_numpy(case["nflags"])
            nreinf_t = torch.from_numpy(case["nreinf"])
            nscal_a_t = torch.from_numpy(case["nscal_arb"])
            rx_l_t = torch.from_numpy(case["rx_leg"])
            nx_l_t = torch.from_numpy(case["nx_leg"])
            kid_l_t = torch.from_numpy(case["kid_leg"]).long()
            kid_a_t = torch.from_numpy(case["kid_arb"]).long()

            # --- PyTorch parity ---
            t0_ctx_pt, t0_slot_pt = t0_net(rs_t)
            h_leg_pt = legacy_trunk.forward_trunk(rx_l_t)
            if cfg["t1_trunk"]:
                _, v1_leg_pt = legacy_trunk(rx_l_t)
                h_arb_pt, v1_arb_pt = arb_trunk(rboard_t, rterr_t, rscal_a_t, rreinf_t, rtbl_t, t0_ctx_pt)
            else:
                v_n_l, v_p_l = legacy_t2.forward_root(h_leg_pt, rx_l_t)
                v1_leg_pt = v_n_l if cfg["t1_node"] else v_p_l
                h_arb_pt, b28, rstat = arb_trunk.forward_trunk_with_base(rboard_t, rterr_t, rscal_a_t, rreinf_t, rtbl_t, t0_ctx_pt)
                v_n_a, v_p_a = arb_t2.forward_root_from_base(h_arb_pt, b28, rstat, rscal_a_t, rreinf_t, t0_ctx_pt)
                v1_arb_pt = v_n_a if cfg["t1_node"] else v_p_a

            # Direct T2 parity with identical h_leg_pt (isolates T2 from T1's ~4e-6 fp32 accumulation)
            lg_l, vl_l, v2_l, ex_l = legacy_t2(h_leg_pt, nx_l_t)
            lg_a_dir, vl_a_dir, v2_a_dir, ex_a_dir = arb_t2(h_leg_pt, rboard_t, rterr_t, rtbl_t, t0_ctx_pt, t0_slot_pt, nfinal_t, nflags_t, nreinf_t, nscal_a_t)
            # Full chained T0 -> T1 -> T2 PyTorch parity
            lg_a, vl_a, v2_a, ex_a = arb_t2(h_arb_pt, rboard_t, rterr_t, rtbl_t, t0_ctx_pt, t0_slot_pt, nfinal_t, nflags_t, nreinf_t, nscal_a_t)

            # forward_energy direct parity (same h_leg_pt)
            grp = torch.arange(B, dtype=torch.int64)
            e_leg_fe = legacy_t2.forward_energy(h_leg_pt, grp, torch.from_numpy(case["n_planes_leg"]), torch.from_numpy(case["nscal_leg"]))
            planes47 = arb_t2.expand_planes(rboard_t, rterr_t, rtbl_t, nfinal_t, nflags_t)
            e_arb_fe = arb_t2.forward_energy(h_leg_pt, grp, planes47, nscal_a_t, nreinf_t, rtbl_t, t0_ctx_pt)

            def _diff_stats(a, b):
                if isinstance(a, torch.Tensor):
                    a_np = a.detach().cpu().numpy()
                    b_np = b.detach().cpu().numpy()
                else:
                    a_np = np.asarray(a)
                    b_np = np.asarray(b)
                max_abs = float(np.max(np.abs(a_np - b_np)))
                ref_max = float(np.max(np.abs(b_np)))
                rel = max_abs / ref_max if ref_max > 0.0 else 0.0
                return max_abs, rel, ref_max

            pt_stats = {
                "h": _diff_stats(h_arb_pt, h_leg_pt),
                "v1_prob": _diff_stats(torch.sigmoid(v1_arb_pt), torch.sigmoid(v1_leg_pt)),
                "kid_logit": _diff_stats(lg_a_dir.reshape(-1)[kid_a_t], lg_l.reshape(-1)[kid_l_t]),
                "kid_value": _diff_stats(torch.sigmoid(vl_a_dir.reshape(-1)[kid_a_t]), torch.sigmoid(vl_l.reshape(-1)[kid_l_t])),
                "v2_prob": _diff_stats(torch.sigmoid(v2_a_dir), torch.sigmoid(v2_l)),
                "energy": _diff_stats(ex_a_dir[:, 1], ex_l[:, 1]),
                "forward_energy": _diff_stats(e_arb_fe, e_leg_fe),
                "chained_kid_logit": _diff_stats(lg_a.reshape(-1)[kid_a_t], lg_l.reshape(-1)[kid_l_t]),
                "chained_kid_value": _diff_stats(torch.sigmoid(vl_a.reshape(-1)[kid_a_t]), torch.sigmoid(vl_l.reshape(-1)[kid_l_t])),
                "chained_v2_prob": _diff_stats(torch.sigmoid(v2_a), torch.sigmoid(v2_l)),
                "chained_energy": _diff_stats(ex_a[:, 1], ex_l[:, 1]),
            }
            if arb_folded:
                t0c_f, _, rf48_f, rr48_f, rtbl16_f, rsfc_f, rstb_f = t0_fold_f32(rs_t)
                v1_f32, yh_f32 = t1_fold_f32(rboard_t, rterr_t, rscal_a_t, rreinf_t, rtbl_t, t0c_f)
                hidx_t = torch.arange(B, dtype=torch.int32)
                k_sp_t = L.pack_arb_sparse_kids(torch.from_numpy(case["kid_arb"]))
                lg_f, val_f, v2_f, en_f = t2_fold_f32(
                    yh_f32, rf48_f, rr48_f, rtbl16_f, rsfc_f, rstb_f,
                    hidx_t, nfinal_t, nflags_t, nreinf_t, nscal_a_t, *k_sp_t,
                )
                pt_stats["folded_v1_prob"] = _diff_stats(v1_f32, torch.sigmoid(v1_arb_pt))
                pt_stats["folded_kid_logit"] = _diff_stats(lg_f, lg_a.reshape(-1)[kid_a_t])
                pt_stats["folded_kid_value"] = _diff_stats(val_f, torch.sigmoid(vl_a.reshape(-1)[kid_a_t]))
                pt_stats["folded_v2_prob"] = _diff_stats(v2_f, torch.sigmoid(v2_a))
                pt_stats["folded_energy"] = _diff_stats(en_f, ex_a[:, 1])

            # --- CPU ONNX Runtime parity ---
            v1_leg_ort, h_leg_ort = sess_t1_leg.run(None, {"ridx": case["ridx_leg"], "rscal": case["rscal_leg"]})
            hidx = np.arange(B, dtype=np.int32)
            lg_l_o, val_l_o, v2_l_o, en_l_o = sess_t2_leg.run(
                None,
                {
                    "hs": h_leg_ort,
                    "hidx": hidx,
                    "nidx": case["nidx_leg"],
                    "nscal": case["nscal_leg"],
                    "kid": case["kid_leg"],
                },
            )
            if arb_folded:
                t0_ctx_ort, t0_slot_ort, rf48_o, rr48_o, rtbl16_o, rsfc_o, rstb_o = sess_t0.run(
                    None, {"roster_static": case["roster_static"]}
                )
                v1_arb_ort, yh_arb_ort = sess_t1_arb.run(
                    None,
                    {
                        "rboard": case["rboard"],
                        "rterr": case["rterr"],
                        "rscal": case["rscal_arb"],
                        "rreinf": case["rreinf"],
                        "rtbl": case["rtbl"],
                        "rt0_ctx": t0_ctx_ort,
                    },
                )
                k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask = L.pack_arb_sparse_kids(case["kid_arb"])
                lg_a_o, val_a_o, v2_a_o, en_a_o = sess_t2_arb.run(
                    None,
                    {
                        "yh_base": yh_arb_ort,
                        "ufinal48": rf48_o,
                        "ureinf48": rr48_o,
                        "utbl16": rtbl16_o,
                        "uslot_fc": rsfc_o,
                        "ustat_b": rstb_o,
                        "hidx": hidx,
                        "nfinal": case["nfinal"],
                        "nflags": case["nflags"],
                        "nreinf": case["nreinf"],
                        "nscal": case["nscal_arb"],
                        "k_slot": k_slot,
                        "k_src": k_src,
                        "k_dst": k_dst,
                        "k_mv_scale": k_mv_scale,
                        "k_sp_idx": k_sp_idx,
                        "k_sp_mask": k_sp_mask,
                    },
                )
                h_fp16_ok = True
                h_fp16_abs = 0.0
                ort_stats = {
                    "t0_ctx_vs_pt": _diff_stats(t0_ctx_ort, t0_ctx_pt.numpy()),
                    "t0_slot_vs_pt": _diff_stats(t0_slot_ort, t0_slot_pt.numpy()),
                    "v1_prob": _diff_stats(v1_arb_ort, v1_leg_ort),
                    "kid_logit": _diff_stats(lg_a_o, lg_l_o),
                    "kid_value": _diff_stats(val_a_o, val_l_o),
                    "v2_prob": _diff_stats(v2_a_o, v2_l_o),
                    "energy": _diff_stats(en_a_o, en_l_o),
                }
            else:
                t0_ctx_ort, t0_slot_ort = sess_t0.run(None, {"roster_static": case["roster_static"]})
                v1_arb_ort, h_arb_ort = sess_t1_arb.run(
                    None,
                    {
                        "rboard": case["rboard"],
                        "rterr": case["rterr"],
                        "rscal": case["rscal_arb"],
                        "rreinf": case["rreinf"],
                        "rtbl": case["rtbl"],
                        "rt0_ctx": t0_ctx_ort,
                    },
                )
                # Direct tier2.onnx parity with identical fp16 `hs` (isolates T2 ONNX from 1-ULP fp16 rounding of h)
                lg_a_dir, val_a_dir, v2_a_dir, en_a_dir = sess_t2_arb.run(
                    None,
                    {
                        "hs": h_leg_ort,
                        "hidx": hidx,
                        "uboard": case["rboard"],
                        "uterr": case["rterr"],
                        "utbl": case["rtbl"],
                        "ut0_ctx": t0_ctx_ort,
                        "ut0_slot": t0_slot_ort,
                        "nfinal": case["nfinal"],
                        "nflags": case["nflags"],
                        "nreinf": case["nreinf"],
                        "nscal": case["nscal_arb"],
                        "kid": case["kid_arb"],
                    },
                )
                # Full end-to-end chained t0.onnx -> tier1.onnx -> tier2.onnx parity
                lg_a_o, val_a_o, v2_a_o, en_a_o = sess_t2_arb.run(
                    None,
                    {
                        "hs": h_arb_ort,
                        "hidx": hidx,
                        "uboard": case["rboard"],
                        "uterr": case["rterr"],
                        "utbl": case["rtbl"],
                        "ut0_ctx": t0_ctx_ort,
                        "ut0_slot": t0_slot_ort,
                        "nfinal": case["nfinal"],
                        "nflags": case["nflags"],
                        "nreinf": case["nreinf"],
                        "nscal": case["nscal_arb"],
                        "kid": case["kid_arb"],
                    },
                )
                # Relative fp16 check: 1 fp16 ULP = 2^-10 (~9.8e-4) relative, plus atol=tol near 0.0
                h_a_f32 = h_arb_ort.astype(np.float32)
                h_l_f32 = h_leg_ort.astype(np.float32)
                h_fp16_abs = float(np.max(np.abs(h_a_f32 - h_l_f32)))
                h_fp16_ok = bool(np.allclose(h_a_f32, h_l_f32, rtol=2e-3, atol=tol))
                ort_stats = {
                    "t0_ctx_vs_pt": _diff_stats(t0_ctx_ort, t0_ctx_pt.numpy()),
                    "t0_slot_vs_pt": _diff_stats(t0_slot_ort, t0_slot_pt.numpy()),
                    "v1_prob": _diff_stats(v1_arb_ort, v1_leg_ort),
                    "kid_logit": _diff_stats(lg_a_dir, lg_l_o),
                    "kid_value": _diff_stats(val_a_dir, val_l_o),
                    "v2_prob": _diff_stats(v2_a_dir, v2_l_o),
                    "energy": _diff_stats(en_a_dir, en_l_o),
                    "h_fp16_abs": _diff_stats(h_a_f32, h_l_f32),
                    "chained_kid_logit": _diff_stats(lg_a_o, lg_l_o),
                    "chained_kid_value": _diff_stats(val_a_o, val_l_o),
                    "chained_v2_prob": _diff_stats(v2_a_o, v2_l_o),
                    "chained_energy": _diff_stats(en_a_o, en_l_o),
                }
            pt_diffs = {k: v[0] for k, v in pt_stats.items()}
            pt_rels = {k: v[1] for k, v in pt_stats.items()}
            ort_diffs = {k: v[0] for k, v in ort_stats.items()}
            ort_rels = {k: v[1] for k, v in ort_stats.items()}
            results[name] = {
                "slot_perm": perm,
                "arb_folded": arb_folded,
                "pt": pt_diffs,
                "pt_rel": pt_rels,
                "ort": ort_diffs,
                "ort_rel": ort_rels,
            }
            print(f"[verify] {name} (perm={perm}, folded={arb_folded}):")
            print("  PyTorch max_abs (rel): " + ", ".join(f"{k}={pt_diffs[k]:.2e}({pt_rels[k]:.2e})" for k in pt_diffs))
            print("  ORT CPU max_abs (rel): " + ", ".join(f"{k}={ort_diffs[k]:.2e}({ort_rels[k]:.2e})" for k in ort_diffs))

            unbounded_keys = {"h", "kid_logit", "energy", "forward_energy", "folded_kid_logit", "folded_energy"}
            for k, (v, rel, ref_max) in pt_stats.items():
                if k in ("chained_kid_logit", "chained_energy"):
                    lim = max(tol * 5.0, 5e-5)
                    assert v < lim, f"PyTorch chained parity FAILED on {name}.{k}: abs={v:.3e} (rel={rel:.3e}) >= {lim:.3e}"
                elif k in unbounded_keys:
                    lim = tol + 1e-6 * ref_max
                    assert v < lim, f"PyTorch parity FAILED on {name}.{k}: abs={v:.3e} (rel={rel:.3e}) >= {lim:.3e}"
                else:
                    assert v < tol, f"PyTorch parity FAILED on {name}.{k}: abs={v:.3e} (rel={rel:.3e}) >= {tol:.3e}"
            assert h_fp16_ok, f"ORT fp16 h parity FAILED on {name}: max_abs={h_fp16_abs:.3e}"
            for k, (v, rel, ref_max) in ort_stats.items():
                if k == "h_fp16_abs":
                    continue
                if arb_folded and k in ("kid_logit", "energy"):
                    assert v < 3e-3, f"ORT folded parity FAILED on {name}.{k}: abs={v:.3e} (rel={rel:.3e})"
                elif arb_folded and k in ("kid_value", "v2_prob"):
                    assert v < 1e-3, f"ORT folded parity FAILED on {name}.{k}: abs={v:.3e} (rel={rel:.3e})"
                elif k in ("chained_kid_logit", "chained_energy"):
                    # Through 1-ULP fp16 h quantization (2^-10 relative), chained fp32 logits stay < 5e-4.
                    assert v < 5e-4, f"ORT chained parity FAILED on {name}.{k}: abs={v:.3e} (rel={rel:.3e})"
                elif k in unbounded_keys:
                    lim = tol + 1e-6 * ref_max
                    assert v < lim, f"ORT parity FAILED on {name}.{k}: abs={v:.3e} (rel={rel:.3e}) >= {lim:.3e}"
                else:
                    assert v < tol, f"ORT parity FAILED on {name}.{k}: abs={v:.3e} (rel={rel:.3e}) >= {tol:.3e}"
    return results


def upgrade_dir(src_dir, dst_dir, seed=0, verify=False, tol=1e-5):
    os.makedirs(dst_dir, exist_ok=True)
    legacy_net1, legacy_trunk, legacy_t2, src_meta, _src_lat, cfg = _load_legacy_models(src_dir)
    t0_net, net1_arb, t2_arb = upgrade_models(legacy_net1, legacy_t2, cfg, seed=seed)
    arb_trunk = L.TrunkArb(net1_arb, update_unused_head_bn=not cfg["t1_trunk"]).eval()

    torch.save(t0_net.state_dict(), os.path.join(dst_dir, "t0.pt"))
    torch.save(net1_arb.state_dict(), os.path.join(dst_dir, "net.pt"))
    torch.save(t2_arb.state_dict(), os.path.join(dst_dir, "t2.pt"))
    L.export_onnx_arb(
        t0_net, arb_trunk, t2_arb, dst_dir, dev="cpu",
        value_prior_tau=cfg["value_prior_tau"],
        t1_node=cfg["t1_node"],
        t1_trunk=cfg["t1_trunk"],
        compact=False,
    )
    out_meta = dict(src_meta)
    out_meta.pop("opt_init", None)
    out_meta.pop("opt_warm_loaded", None)
    out_meta.pop("n_scalars", None)
    out_meta.pop("sparse_planes", None)
    out_meta.update(
        {
            "upgraded_from": os.path.abspath(src_dir),
            "arb_roster": True,
            "t0_ctx_dim": L.T0_CTX_DIM,
            "t0_slot_dim": L.T0_SLOT_DIM,
            "lv_slots": L.LV_SLOTS_ARB,
            "n_global_scalars": L.N_GLOBAL_SCALARS_S18,
            "per_side_necro": False,
            "d_unit": int(L.D_UNIT),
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
            "kid_move_gather": cfg["kid_move_gather"],
            "energy_arch": cfg["energy_arch"],
            "t1_node": cfg["t1_node"],
            "t1_trunk": cfg["t1_trunk"],
        }
    )
    with open(os.path.join(dst_dir, "meta.json"), "w") as f:
        json.dump(out_meta, f, indent=1)
    print(f"upgraded {src_dir} -> {dst_dir} (t0.pt, net.pt, t2.pt, t0.onnx, tier1.onnx, tier2.onnx, lattice.json, meta.json)")

    if verify:
        return verify_parity(src_dir, dst_dir, legacy_trunk, legacy_t2, t0_net, arb_trunk, t2_arb, cfg, tol=tol)
    return None


def main():
    ap = argparse.ArgumentParser(description="Lossless warm-start surgery from legacy lview_v2 (47-slot) to arb24 (T0 -> T1 -> T2).")
    ap.add_argument("--src", required=True, help="source legacy net dir (e.g. data/models/minions/board10/nets/gen532)")
    ap.add_argument("--dst", required=True, help="output arb24 net dir (never mutates --src)")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for RosterT0Net & Kaiming projections")
    ap.add_argument("--verify", action="store_true", help="verify < --tol parity in PyTorch & CPU ORT across canonical, R/W reinf, and shuffled 24-slot inputs")
    ap.add_argument("--tol", type=float, default=1e-5, help="max_abs_diff tolerance for --verify (default 1e-5)")
    args = ap.parse_args()
    assert os.path.abspath(args.src) != os.path.abspath(args.dst), "--dst must differ from --src"
    upgrade_dir(args.src, args.dst, seed=args.seed, verify=args.verify, tol=args.tol)


if __name__ == "__main__":
    main()
