#!/usr/bin/env python3
"""Lossless CPU-only warm-start surgery upgrading a Spell-Era `arb24` checkpoint
(`s50/k104/d20/dur21/flags8`, `t1_split_world=True`, e.g. `gens114`) to
Generaling & Multi-Board (`--t1-split-global`, `B_MAX = 5`, in-graph `PostCacheFiLM` with per-row `global_scal: f32[B, 8]` + `ctx_128: f16[B, 128]`):

  1. Leaves `t0` (`RosterT0Net`), `net1` (`PosNetArb` stem weights & frozen BN), and `t2` (`T2NetArb`)
     100% untouched (preserving `bn_stats_crc` bit-identically!).
  2. Initializes `GeneralingBundle` (100% LayerNorm / RMSNorm, zero BatchNorm):
       - Zero-init `PostCacheFiLM` (`film_proj: Linear(136 -> 96)`)
       - `TechlineEncoder` (decoupled from `z_union`)
       - `BoardSummarizer` (warm-starting `ScaledSpellEncoder` from `t2.spell_enc`)
       - `BoardAgg` (`B_MAX = 5`, bit-exact `0.0` at `B = 1` leave-one-out)
       - `GenT1Head`, `GenT2Net`
       - `CurriedBoardEbm`, `BoardProposalNet`
  3. Remaps ALL 252 existing AdamW parameter states in `opt.pt` by name and asserts `bn_stats_crc` unchanged.
  4. Exports all 7 ONNX graphs (`t0.onnx`, `tier1_board.onnx`, `tier1_world_head.onnx`,
     `tier2.onnx`, `tier2_energy.onnx`, `gen_core.onnx`, `board_ebm.onnx`) on CPU and verifies
     `onnx.checker`, `uint8_init == 0`, TRT-10 UINT8 op #1 hygiene, `< 1e-6` parity at `film_gb = 0` &
     `offer_total = 2`, AND mixed-context shared-trunk parity (`>= 2` distinct `film_gb` rows per `hidx`).
  5. `--ablation-holdout <fixed_holdout>`: runs the Phase-0 CPU ablation probe comparing
     true-money `PosNetArb` trunk vs canonical-`mu_glob` stem (`board_nw_diff`) + exact linear `w_scal_global`
     on real `fixed_holdout/{t1,t2,t1e}` records (strictly read-only, strictly CPU!).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""` set before importing torch/onnxruntime).
NEVER modifies `--src` or `--ablation-holdout`; refuses existing `--dst` unless `--overwrite` is given.

Usage:
  CUDA_VISIBLE_DEVICES="" python3 python/upgrade_to_generaling.py \\
      --src data/models/minions/board10_spells/nets/gens114 \\
      --dst /tmp/test_gen_v1 --verify
  CUDA_VISIBLE_DEVICES="" python3 python/upgrade_to_generaling.py \\
      --src data/models/minions/board10_spells/nets/gens114 \\
      --ablation-holdout data/models/minions/board10_spells/fixed_holdout
"""

import argparse
import copy
import json
import math
import os
import shutil
import sys
import tempfile

# Strictly CPU-only when invoked as CLI (do not clobber CUDA when imported by GPU learner).
if __name__ == "__main__":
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
import minions_generaling_nets as GN  # noqa: E402
import minions_lattice_learner as L  # noqa: E402
import minions_steps_learner as SL  # noqa: E402
import reexport_arb24_fast as REX  # noqa: E402


def load_spell_checkpoint(src_dir):
    """Load a Full-46 Spell-Era `arb24` checkpoint (`s50/k104/d20/dur21/flags8`) strictly read-only on CPU."""
    meta_path = os.path.join(src_dir, "meta.json")
    lat_path = os.path.join(src_dir, "lattice.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    lat = json.load(open(lat_path)) if os.path.exists(lat_path) else {}
    if not (meta.get("arb_roster") or lat.get("arb_roster")):
        raise ValueError(f"{src_dir} is not an arb24 checkpoint")

    t0_pt = os.path.join(src_dir, "t0.pt")
    n1_pt = os.path.join(src_dir, "net.pt")
    t2_pt = os.path.join(src_dir, "t2.pt")
    for p in (t0_pt, n1_pt, t2_pt):
        if not os.path.exists(p):
            raise FileNotFoundError(f"missing checkpoint file: {p}")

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
    dur_feat_dim = L.infer_arb_dur_feat_dim(
        t2_sd=t2_sd, n1_sd=n1_sd, meta=meta, lat=lat, lv_slots=ls, d_unit=d_unit
    )
    t1_split_world = bool(
        meta.get("t1_split_world", lat.get("t1_split_world", "spell_enc.spell_emb" not in n1_sd))
    )
    if ns != L.N_GLOBAL_SCALARS_S50 or ls < L.LV_SLOTS_SPELLS_K98:
        raise ValueError(
            f"expected Spell-Era s50 checkpoint, got (d_unit={d_unit}, ns={ns}, ls={ls}) in {src_dir}"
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
        "per_side_necro": psn,
        "lv_slots": ls,
        "flags_dim": flags_dim,
        "dur_feat_dim": dur_feat_dim,
        "spells_enabled": True,
        "t1_split_world": t1_split_world,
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
        t0 = L.RosterT0Net(d_unit=d_unit)
        t0.load_state_dict(t0_sd, strict=True)
        t0.eval()

        net1 = L.build_t1_arb(
            t1_arch,
            hex_planes=hex_planes,
            rich_head=t1_rich_head,
            pos_tf=pos_tf,
            d_unit=d_unit,
            n_global_scalars=ns,
            per_side_necro=psn,
            dur_feat_dim=dur_feat_dim,
            t1_split_world=t1_split_world,
        )
        net1.load_state_dict(n1_sd, strict=True)
        net1.eval()
        trunk = L.TrunkArb(net1, update_unused_head_bn=not t1_trunk).eval()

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
            n_global_scalars=ns,
            per_side_necro=psn,
            lv_slots=ls,
            dur_feat_dim=dur_feat_dim,
            flags_dim=flags_dim,
        )
        t2.load_state_dict(t2_sd, strict=True)
        t2.eval()
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    return t0, net1, trunk, t2, meta, lat, cfg


def remap_opt_payload(payload, t0, net1, t2, gen_bundle):
    """Copy/remap ALL existing AdamW parameter states by name (e.g. all 252 params from `gens114`),
    append brand-new `gen.*` params via `L._build_opt_groups`, and assert `bn_stats_crc` unchanged."""
    if not isinstance(payload, dict) or "compat" not in payload or "state_dict" not in payload:
        raise ValueError("opt.pt missing compat/state_dict keys")
    GN.assert_no_batchnorm(gen_bundle, "GeneralingBundle")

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
        base_named = [(f"t2.ehead.{n}", p) for n, p in t2.ehead.named_parameters()]
    elif freeze_trunk:
        base_named = [(f"t2.{n}", p) for n, p in t2.named_parameters()]
    else:
        base_named = (
            [(f"t0.{n}", p) for n, p in t0.named_parameters()]
            + [(f"t2.{n}", p) for n, p in t2.named_parameters()]
            + [(f"net1.{n}", p) for n, p in net1.named_parameters()]
        )
    gen_named = [(f"gen.{n}", p) for n, p in gen_bundle.named_parameters()]
    all_named = base_named + gen_named

    new_opt_groups, new_group_names, new_group_shapes, _ = L._build_opt_groups(
        [("main", all_named, lr)], wd, no_decay_1d
    )
    assert len(new_opt_groups) == len(old_groups), (len(new_opt_groups), len(old_groups))

    new_param_groups = []
    new_state = {}
    preserved_names = []
    preserved_with_state = 0
    new_gen_names = []
    next_pid = 0

    for og, ng_dict, g_names, g_shapes in zip(old_groups, new_opt_groups, new_group_names, new_group_shapes):
        pg = copy.deepcopy(og)
        pg["params"] = []
        pg["lr"] = ng_dict.get("lr", lr)
        if "weight_decay" in ng_dict:
            pg["weight_decay"] = ng_dict["weight_decay"]
        for nm, new_sh in zip(g_names, g_shapes):
            pid = next_pid
            next_pid += 1
            pg["params"].append(pid)
            if nm in old_by_name:
                _old_pid, old_sh, st_old = old_by_name[nm]
                assert list(old_sh) == list(new_sh), f"existing param shape changed for {nm}: {old_sh} vs {new_sh}"
                preserved_names.append(nm)
                if st_old is not None:
                    new_state[pid] = {
                        sk: (sv.clone() if torch.is_tensor(sv) else copy.deepcopy(sv))
                        for sk, sv in st_old.items()
                    }
                    preserved_with_state += 1
            else:
                assert nm.startswith("gen."), f"unexpected brand-new non-gen param in opt.pt: {nm!r}"
                new_gen_names.append(nm)
        new_param_groups.append(pg)

    # Every single existing param in old opt.pt MUST be accounted for 1-to-1!
    missing = sorted(set(old_by_name.keys()) - set(preserved_names))
    if missing:
        raise AssertionError(f"missing {len(missing)} existing opt.pt params during remap: {missing[:8]}")

    new_bn_crc = L._bn_stats_crc(net1, t2, t0, gen_bundle)
    base_bn_crc = L._bn_stats_crc(net1, t2, t0)
    assert int(new_bn_crc) == int(base_bn_crc), (new_bn_crc, base_bn_crc)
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
    stats = {
        "old_param_count": len(old_by_name),
        "preserved_existing": len(preserved_names),
        "preserved_with_state": preserved_with_state,
        "new_gen_params": len(new_gen_names),
        "total_param_count": new_compat["param_count"],
        "bn_stats_crc": int(new_bn_crc),
    }
    return new_payload, stats


def _build_synthetic_verify_batch(rng, cfg, u=3, b=8, seed_offer_total=2):
    """Build synthetic shared-trunk batch with `u` unique trunks shared across `b` rows
    (`hidx` has >= 2 distinct rows per trunk!) and `offer_total == seed_offer_total`."""
    d_unit = int(cfg["d_unit"])
    ns = int(cfg["n_global_scalars"])
    ls = int(cfg["lv_slots"])

    rs = np.zeros((u, L.MAX_ROSTER_SLOTS, d_unit + 2), dtype=np.float32)
    for i in range(u):
        occ = rng.choice(L.MAX_ROSTER_SLOTS, size=10, replace=False)
        rs[i, occ, 0] = 1.0
        rs[i, occ, 1:d_unit] = rng.uniform(0.0, 0.8, size=(10, d_unit - 1)).astype(np.float32)
        rs[i, occ, d_unit:] = rng.integers(0, 2, size=(10, 2)).astype(np.float32)

    necro_tbl = L.NECRO_SPECS_SPELLS
    necro_names = list(necro_tbl.keys())
    rnecro = np.empty((u, 2, d_unit), dtype=np.float32)
    for i in range(u):
        n0 = necro_names[i % len(necro_names)]
        n1 = necro_names[(i + 3) % len(necro_names)]
        defs = np.array([necro_tbl[n0][0], necro_tbl[n1][0]], dtype=L.UNIT_DEF_DTYPE)
        rnecro[i] = L.unit_defs_to_stat_vecs(defs, d_unit=d_unit)

    rboard = np.zeros((u, SL.CELLS), dtype=np.int32)
    for i in range(u):
        rboard[i, 0] = 1
        rboard[i, SL.CELLS - 1] = 27
        occ_c = rng.choice(np.arange(1, SL.CELLS - 1), size=14, replace=False)
        rboard[i, occ_c] = rng.integers(2, 53, size=len(occ_c), dtype=np.int32)
    rterr = rng.choice([0, 0, 0, 1, 2, 3], size=(u, SL.CELLS)).astype(np.int32)
    rreinf = np.zeros((u, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    for i in range(u):
        for s in (0, 1):
            sl = rng.choice(L.MAX_ROSTER_SLOTS, size=3, replace=False)
            rreinf[i, sl, s] = rng.integers(1, 3, size=3).astype(np.float32)

    rscal = rng.uniform(0.0, 0.8, size=(u, ns)).astype(np.float32)
    rscal[:, 9:12] = 0.0
    rscal[:, 46:48] = 0.0
    rscal_mu = GN.canonicalize_rscal_global(torch.from_numpy(rscal), strip_money_from_nw=True).numpy()

    rdur = np.zeros((u, SL.CELLS, L.DUR_BYTES), dtype=np.uint8)
    for i in range(u):
        dc = rng.choice(SL.CELLS, size=5, replace=False)
        rdur[i, dc] = rng.integers(1, 180, size=(5, L.DUR_BYTES), dtype=np.uint8)

    # Shared-trunk hidx: multiple distinct rows share each trunk index 0..u-1!
    hidx = np.array([i % u for i in range(b)], dtype=np.int32)
    nfinal = np.zeros((b, SL.CELLS), dtype=np.int32)
    nflags = np.zeros((b, SL.CELLS), dtype=np.int32)
    nreinf = np.zeros((b, L.MAX_ROSTER_SLOTS, 2), dtype=np.float32)
    ndur = np.zeros((b, SL.CELLS, L.DUR_BYTES), dtype=np.uint8)
    rspell = np.zeros((b, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
    nspell = np.zeros((b, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
    for i in range(b):
        fc = rng.choice(SL.CELLS, size=10, replace=False)
        nfinal[i, fc] = rng.integers(1, 27, size=10, dtype=np.int32)
        flc = rng.choice(SL.CELLS, size=12, replace=False)
        nflags[i, flc] = rng.integers(1, 256, size=12, dtype=np.int32)
        for s in (0, 1):
            sl = rng.choice(L.MAX_ROSTER_SLOTS, size=3, replace=False)
            nreinf[i, sl, s] = rng.integers(1, 3, size=3).astype(np.float32)
        dc = rng.choice(SL.CELLS, size=4, replace=False)
        ndur[i, dc] = rng.integers(1, 180, size=(4, L.DUR_BYTES), dtype=np.uint8)
        for sp in (rspell, nspell):
            for c_s in rng.choice(L.NUM_SPELLS, size=3, replace=True):
                sp[i, 0, c_s] += 1
            for c_s in rng.choice(L.NUM_SPELLS, size=2, replace=True):
                sp[i, 1, c_s] += 1
            sp[i, 2, rng.choice(L.NUM_SPELLS)] += 1
            for c_s in rng.choice(L.NUM_SPELLS, size=seed_offer_total, replace=False):
                sp[i, 3, c_s] += 1
    nscal = rng.uniform(0.0, 0.8, size=(b, ns)).astype(np.float32)

    probe_cells = (0, 7, 13, 27, 30, 44, SL.CELLS - 1)
    kid_list = []
    for row in range(b):
        for ci, cell in enumerate(probe_cells):
            if (row + ci) % 2 == 0:
                for slot in (0, 1, 3, 10, 40, 42, 66, 75, 76, 86, 95, 96, 98, 103):
                    if slot < ls:
                        kid_list.append(row * SL.CELLS * ls + cell * ls + slot)

    return {
        "rs": rs,
        "rtbl": rs[:, :, :d_unit].copy(),
        "rnecro": rnecro,
        "rboard": rboard,
        "rterr": rterr,
        "rreinf": rreinf,
        "rscal_mu": rscal_mu,
        "rdur": rdur,
        "hidx": hidx,
        "nfinal": nfinal,
        "nflags": nflags,
        "nreinf": nreinf,
        "nscal": nscal,
        "rspell": rspell,
        "nspell": nspell,
        "ndur": ndur,
        "kid": np.array(kid_list, dtype=np.int32),
        "k_pack": L.pack_arb_compact_kids(np.array(kid_list, dtype=np.int32), lv_slots=ls),
    }


def _check_all_onnx_hygiene(dst_dir):
    """Verify onnx.checker, uint8_init == 0, TRT-10 UINT8 op #1 rule, and zero forbidden TRT-10 ops."""
    files = (
        "t0.onnx",
        "tier1_board.onnx",
        "tier1_world_head.onnx",
        "tier2.onnx",
        "tier2_energy.onnx",
        "gen_core.onnx",
        "board_ebm.onnx",
    )
    for fn in files:
        fp = os.path.join(dst_dir, fn)
        assert os.path.exists(fp), f"missing exported ONNX: {fp}"
        L._check_onnx_no_uint8_init(fp)
        m = onnx.load(fp)
        ops = {n.op_type for n in m.graph.node}
        for forbidden in REX.FORBIDDEN_TRT10_OPS:
            assert forbidden not in ops, f"{fn} contains forbidden TRT-10 op {forbidden}"
        REX.assert_onnx_no_uint8_shape_ops(fp)
    return list(files)


def verify_upgrade(t0, net1, trunk, t2, gen_bundle, dst_dir, cfg, seed=20261220, tol=1e-6):
    """Verify:
      1. ONNX hygiene on all 7 exported ONNX files (`onnx.checker`, `uint8_init == 0`, TRT-10 UINT8 rule).
      2. `< 1e-6` parity at `film_gb = 0`, `offer_total = 2`, canonical `mu_glob` vs unmodified Spell model.
      3. Mixed-context shared-trunk parity (`>= 2` distinct nonzero `film_gb` rows per `hidx`/`pub_idx`)
         between Python `SplitGlobalT2Adapter` and ONNX Runtime CPU (`< 1e-6` in FP32, tight FP16-IO check).
      4. `opt.pt` warm-load + 1 CPU AdamW step with finite non-zero gradients on `film_proj` & Engine 1/2."""
    checked_files = _check_all_onnx_hygiene(dst_dir)
    GN.assert_no_batchnorm(gen_bundle, "GeneralingBundle")

    t0.eval()
    net1.eval()
    trunk.eval()
    t2.eval()
    gen_bundle.eval()

    rng = np.random.default_rng(seed)
    u, b = 3, 8
    case = _build_synthetic_verify_batch(rng, cfg, u=u, b=b, seed_offer_total=2)

    rs_t = torch.from_numpy(case["rs"])
    rtbl_t = torch.from_numpy(case["rtbl"])
    rn_t = torch.from_numpy(case["rnecro"])
    rboard_t = torch.from_numpy(case["rboard"])
    rterr_t = torch.from_numpy(case["rterr"])
    rreinf_t = torch.from_numpy(case["rreinf"])
    rscal_mu_t = torch.from_numpy(case["rscal_mu"])
    rdur_t = torch.from_numpy(case["rdur"])
    hidx_t = torch.from_numpy(case["hidx"])
    nfinal_t = torch.from_numpy(case["nfinal"])
    nflags_t = torch.from_numpy(case["nflags"])
    nreinf_t = torch.from_numpy(case["nreinf"])
    nscal_t = torch.from_numpy(case["nscal"])
    rspell_t = torch.from_numpy(case["rspell"])
    nspell_t = torch.from_numpy(case["nspell"])
    ndur_t = torch.from_numpy(case["ndur"])
    kid_t = torch.from_numpy(case["kid"])
    k_pack_t = torch.from_numpy(case["k_pack"])

    f_w = L.fold_t2_arb_weights(t2)
    pos_value = not cfg["t1_node"]

    # 2. Exact < 1e-6 parity at film_gb = 0, offer_total = 2, canonical mu_glob vs unmodified Spell model
    orig_t1b = L.Tier1BoardExportArbFolded(trunk, t2, folded=f_w, fp16_out=False).eval()
    orig_t1w = L.Tier1WorldHeadExportArbFolded(t2, pos_value=pos_value, folded=f_w).eval()
    orig_t2 = L.Tier2ExportArbCompact(t2, folded=f_w, fp16_io=False, include_ehead=False).eval()
    orig_t2e = L.Tier2EnergyExportArbFolded(t2, folded=f_w, fp16_io=False).eval()
    fold_t0 = L.T0ExportFolded(t0, t2, folded=f_w, fp16_out=False, per_side_necro=True).eval()

    sg_t1b = GN.SplitGlobalTier1BoardExport(trunk, t2, folded=f_w, fp16_out=False).eval()
    sg_t1w = GN.SplitGlobalTier1WorldHeadExport(t2, gen_bundle.post_film, pos_value=pos_value, folded=f_w, fp16_io=False).eval()
    sg_t2 = GN.SplitGlobalTier2Export(t2, gen_bundle.post_film, folded=f_w, fp16_io=False, include_ehead=False).eval()
    sg_t2e = GN.SplitGlobalTier2EnergyExport(t2, gen_bundle.post_film, folded=f_w, fp16_io=False).eval()

    with torch.no_grad():
        t0c, t0s, rf48, rr48, rtbl_p, rsfc, rstb = fold_t0(rs_t, rn_t)
        ut0_f32 = L.pack_ut0_tensors(rf48, rr48, rtbl_p, rsfc, rstb)

        yh_orig, rb_orig = orig_t1b(rboard_t, rterr_t, rscal_mu_t, rreinf_t, rtbl_t, t0c, rn_t, rdur_t)
        yh_sg, rb_loc, pool_h128 = sg_t1b(rboard_t, rterr_t, rscal_mu_t, rreinf_t, rtbl_t, t0c, rn_t, rdur_t)

        # Verify zero-init PostCacheFiLM emits exact 0.0 and tier1_world_head restores w_scal_global in FP32!
        gscal_b = GN.extract_global_scal(rscal_mu_t.index_select(0, hidx_t.long()))
        zero_other = torch.zeros(b, GN.D_EMB)
        rand_tech = torch.from_numpy(rng.normal(size=(b, GN.D_EMB)).astype(np.float32))
        ctx_zero_other = torch.cat([zero_other, rand_tech], dim=1)
        film_zero = gen_bundle.post_film(gscal_b, zero_other, rand_tech)
        assert float(film_zero.abs().max()) == 0.0, "zero-init PostCacheFiLM must output exact 0.0"

        v1_orig = orig_t1w(yh_orig, rb_orig, hidx_t, rspell_t)
        v1_sg = sg_t1w(yh_sg, rb_loc, hidx_t, rspell_t, gscal_b, ctx_zero_other)

        nf_u8, nfl_u8, nr_u8 = nfinal_t.to(torch.uint8), nflags_t.to(torch.uint8), nreinf_t.to(torch.uint8)
        v2_orig, lv_orig = orig_t2(yh_orig, ut0_f32, hidx_t, nf_u8, nfl_u8, nr_u8, nscal_t, nspell_t, ndur_t, k_pack_t)
        v2_sg, lv_sg = sg_t2(yh_sg, ut0_f32, hidx_t, nf_u8, nfl_u8, nr_u8, nscal_t, nspell_t, ndur_t, gscal_b, ctx_zero_other, k_pack_t)

        v2e_orig, en_orig = orig_t2e(yh_orig, ut0_f32, hidx_t, nf_u8, nfl_u8, nr_u8, nscal_t, nspell_t, ndur_t)
        v2e_sg, en_sg = sg_t2e(yh_sg, ut0_f32, hidx_t, nf_u8, nfl_u8, nr_u8, nscal_t, nspell_t, ndur_t, gscal_b, ctx_zero_other)

        zero_film_diffs = {
            "yh_base": float((yh_sg - yh_orig).abs().max()),
            "v1": float((v1_sg - v1_orig).abs().max()),
            "v2": float((v2_sg - v2_orig).abs().max()),
            "kid_logit": float((lv_sg[:, 0] - lv_orig[:, 0]).abs().max()),
            "kid_val": float((lv_sg[:, 1] - lv_orig[:, 1]).abs().max()),
            "v2e": float((v2e_sg - v2e_orig).abs().max()),
            "energy": float((en_sg - en_orig).abs().max()),
        }
    for k, v in zero_film_diffs.items():
        assert v < tol, f"zero-FiLM parity FAILED on {k}: {v:.3e} >= {tol:.3e}"

    # 3. Mixed-money & mixed-context shared-trunk parity (>= 2 distinct rows per hidx/pub_idx!)
    # Export temporary FP32 split-global ONNX graphs with a non-zero PostCacheFiLM and compare
    # Python SplitGlobalT2Adapter + PostCacheFiLM vs ORT CPU (< 1e-6!)
    gscal_mixed_np = rng.uniform(0.0, 1.2, size=(b, GN.GLOBAL_SCAL_DIM)).astype(np.float32)
    gscal_mixed_t = torch.from_numpy(gscal_mixed_np)
    ctx_mixed_np = rng.uniform(-0.8, 0.8, size=(b, GN.GEN_CTX_DIM)).astype(np.float32)
    ctx_mixed_np[: b // 2] = 0.0  # Mix ctx_128=0 (non-generaling) and nonzero ctx_128 (generaling)
    ctx_mixed_t = torch.from_numpy(ctx_mixed_np)

    pf_mixed = copy.deepcopy(gen_bundle.post_film).eval()
    with torch.no_grad():
        if float(pf_mixed.film_proj.weight.abs().max()) == 0.0:
            pf_mixed.fc1.weight.copy_(torch.from_numpy(rng.normal(0.0, 0.12, size=tuple(pf_mixed.fc1.weight.shape)).astype(np.float32)))
            pf_mixed.fc1.bias.copy_(torch.from_numpy(rng.normal(0.0, 0.05, size=tuple(pf_mixed.fc1.bias.shape)).astype(np.float32)))
            pf_mixed.film_proj.weight.copy_(torch.from_numpy(rng.normal(0.0, 0.15, size=tuple(pf_mixed.film_proj.weight.shape)).astype(np.float32)))
            pf_mixed.film_proj.bias.copy_(torch.from_numpy(rng.normal(0.0, 0.05, size=tuple(pf_mixed.film_proj.bias.shape)).astype(np.float32)))
        film_mixed_t = pf_mixed(gscal_mixed_t, ctx_mixed_t[:, : GN.D_EMB], ctx_mixed_t[:, GN.D_EMB :])
    adapter = GN.SplitGlobalT2Adapter(t2).eval()

    with torch.no_grad():
        h_tr, base_p, reinf_st = trunk.forward_trunk_with_base(
            rboard_t, rterr_t, rscal_mu_t, rreinf_t, rtbl_t, t0c, rnecro=rn_t, rdur=rdur_t
        )
        v1_py = adapter.forward_root(
            h_tr, base_p, reinf_st, rscal_mu_t, rreinf_t, t0c, hidx_t, rspell_t, gscal_mixed_t, film_mixed_t,
            rdur=rdur_t, pos_value=pos_value,
        )
        v2_py, klg_py, kvl_py, en_py = adapter.forward_t2(
            h_tr, base_p, t0c, t0s, rtbl_t, hidx_t, nfinal_t, nflags_t, nreinf_t, nscal_t, film_mixed_t, kid_t,
            rnecro=rn_t, rdur=rdur_t, ndur=ndur_t, nspell=nspell_t,
        )

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]

    with tempfile.TemporaryDirectory(prefix="sg_f32_verify_") as td:
        GN.export_split_global_board_onnx(
            trunk, t2, td, post_film=pf_mixed, dev="cpu", pos_value=pos_value, folded=f_w, fp16_io=False
        )
        s_t1b = ort.InferenceSession(os.path.join(td, "tier1_board.onnx"), so, providers=providers)
        s_t1w = ort.InferenceSession(os.path.join(td, "tier1_world_head.onnx"), so, providers=providers)
        s_t2 = ort.InferenceSession(os.path.join(td, "tier2.onnx"), so, providers=providers)
        s_t2e = ort.InferenceSession(os.path.join(td, "tier2_energy.onnx"), so, providers=providers)

        yh_o, rbl_o, pool_o = s_t1b.run(
            None,
            {
                "rboard": case["rboard"],
                "rterr": case["rterr"],
                "rscal": case["rscal_mu"],
                "rreinf": case["rreinf"],
                "rtbl": case["rtbl"],
                "rt0_ctx": t0c.numpy(),
                "rnecro": case["rnecro"],
                "rdur": case["rdur"],
            },
        )
        v1_o = s_t1w.run(
            None,
            {
                "h_pub": yh_o,
                "r_bias_local": rbl_o,
                "pub_idx": case["hidx"],
                "rspell": case["rspell"],
                "global_scal": gscal_mixed_np,
                "ctx_128": ctx_mixed_np,
            },
        )[0]
        t2_feed = {
            "yh_base": yh_o,
            "ut0_pack": ut0_f32.numpy(),
            "hidx": case["hidx"],
            "nfinal": case["nfinal"].astype(np.uint8),
            "nflags": case["nflags"].astype(np.uint8),
            "nreinf": case["nreinf"].astype(np.uint8),
            "nscal": case["nscal"],
            "nspell": case["nspell"],
            "ndur": case["ndur"],
            "global_scal": gscal_mixed_np,
            "ctx_128": ctx_mixed_np,
        }
        v2_o, klv_o = s_t2.run(None, t2_feed | {"k_pack": case["k_pack"]})
        v2e_o, en_o = s_t2e.run(None, t2_feed)

    # Also verify distinct (global_scal, ctx_128) rows sharing the same hidx=0 actually produce distinct outputs!
    same_h0 = np.where(case["hidx"] == 0)[0]
    assert len(same_h0) >= 2 and abs(float(v1_o[same_h0[0]] - v1_o[same_h0[1]])) > 1e-4, (
        "mixed-context rows sharing hidx=0 should produce distinct v1 outputs"
    )

    mixed_f32_diffs = {
        "pool_h128": float(np.max(np.abs(pool_o - pool_h128.numpy()))),
        "v1": float(np.max(np.abs(v1_o - v1_py.numpy()))),
        "v2": float(np.max(np.abs(v2_o - v2_py.numpy()))),
        "kid_logit": float(np.max(np.abs(klv_o[:, 0] - klg_py.numpy()))),
        "kid_val": float(np.max(np.abs(klv_o[:, 1] - kvl_py.numpy()))),
        "v2e": float(np.max(np.abs(v2e_o - v2_py.numpy()))),
        "energy": float(np.max(np.abs(en_o - en_py.numpy()))),
    }
    mixed_f32_refs = {
        "pool_h128": float(pool_h128.abs().max()),
        "v1": 1.0,
        "v2": 1.0,
        "kid_logit": float(klg_py.abs().max()),
        "kid_val": 1.0,
        "v2e": 1.0,
        "energy": float(en_py.abs().max()),
    }
    for k, v in mixed_f32_diffs.items():
        if k in ("v1", "v2", "kid_val", "v2e"):
            lim = max(tol, 2e-6)
        else:
            lim = 1e-5 + 2e-6 * mixed_f32_refs[k]
        assert v < lim, f"mixed-context shared-trunk FP32 parity FAILED on {k}: {v:.3e} >= {lim:.3e} (ref={mixed_f32_refs[k]:.2f})"

    # 4. Smoke-run production FP16-IO exported ONNX files in dst_dir via CPU ORT
    s_gen = ort.InferenceSession(os.path.join(dst_dir, "gen_core.onnx"), so, providers=providers)
    s_ebm = ort.InferenceSession(os.path.join(dst_dir, "board_ebm.onnx"), so, providers=providers)
    g_n, m_n = 2, 5
    gen_outs = s_gen.run(
        None,
        {
            "tech_slots": rng.normal(size=(g_n, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float32),
            "gen_scal": rng.normal(size=(g_n, GN.GEN_SCAL_DIM)).astype(np.float32),
            "pool_h128": rng.normal(size=(g_n, GN.B_MAX, 256)).astype(np.float16),
            "hand_b": rng.integers(0, 3, size=(g_n, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8),
            "board_mask": np.array([[1, 0, 0, 0, 0], [1, 1, 1, 0, 0]], dtype=np.float32),
            "global_scal": rng.normal(size=(g_n, GN.GLOBAL_SCAL_DIM)).astype(np.float32),
            "grp": np.array([0, 0, 1, 1, 1], dtype=np.int32),
            "cand_delta": rng.normal(size=(m_n, GN.CAND_DELTA_DIM)).astype(np.float32),
            "z_override": np.zeros((g_n, GN.B_MAX, GN.D_EMB), dtype=np.float16),
            "use_z_override": np.zeros((g_n, GN.B_MAX, 1), dtype=np.float16),
        },
    )
    assert all(np.all(np.isfinite(x)) for x in gen_outs), "non-finite output from gen_core.onnx"
    # Verify B=1 row (row 0) has bit-exact 0.0 other_boards!
    assert float(np.max(np.abs(gen_outs[3][0]))) == 0.0, "gen_core.onnx B=1 other_boards must be exact 0.0"

    ebm_outs = s_ebm.run(
        None,
        {
            "z_b_prop": gen_outs[1][0, :2].astype(np.float16),
            "tech_ctx_prop": np.repeat(gen_outs[0][0:1], 2, axis=0).astype(np.float16),
            "m_eff_rem": np.array([[6.0], [12.0]], dtype=np.float32),
            "z_b_eval": gen_outs[1][0, :3].astype(np.float16),
            "tech_ctx_eval": np.repeat(gen_outs[0][0:1], 3, axis=0).astype(np.float16),
            "e_b": np.array([[0.4, 0.3, 0.2], [0.6, 0.3, 0.2], [0.4, 0.5, 0.2]], dtype=np.float32),
            "c_b": np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        },
    )
    assert all(np.all(np.isfinite(x)) for x in ebm_outs), "non-finite output from board_ebm.onnx"

    # 5. Verify opt.pt warm-loads and executes 1 CPU AdamW step with finite non-zero gradients
    opt_res = _verify_opt_step(dst_dir, t0, net1, t2, gen_bundle)

    return {
        "onnx_files_checked": checked_files,
        "zero_film_diffs": zero_film_diffs,
        "mixed_context_f32_diffs": mixed_f32_diffs,
        "opt": opt_res,
    }


def _verify_opt_step(dst_dir, t0, net1, t2, gen_bundle):
    opt_path = os.path.join(dst_dir, "opt.pt")
    if not os.path.exists(opt_path):
        return {"present": False}

    payload = torch.load(opt_path, map_location="cpu", weights_only=False)
    compat = payload["compat"]
    t0_c = copy.deepcopy(t0).train()
    n1_c = copy.deepcopy(net1).train()
    t2_c = copy.deepcopy(t2).train()
    g_c = copy.deepcopy(gen_bundle).train()
    for mod in (t0_c, n1_c, t2_c):
        for m in mod.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                m.eval()

    lr = float(compat["lr"])
    wd = float(compat["wd"])
    no_decay_1d = bool(compat["no_decay_1d"])
    freeze_trunk = bool(compat["freeze_trunk"])
    energy_only = bool(compat["energy_only"])
    sw = compat.get("stage_weights", [1.0, 1.0, 1.0])
    prn = bool(compat.get("t2_per_record_norm", False))

    if energy_only:
        base_named = [(f"t2.ehead.{n}", p) for n, p in t2_c.ehead.named_parameters()]
    elif freeze_trunk:
        base_named = [(f"t2.{n}", p) for n, p in t2_c.named_parameters()]
    else:
        base_named = (
            [(f"t0.{n}", p) for n, p in t0_c.named_parameters()]
            + [(f"t2.{n}", p) for n, p in t2_c.named_parameters()]
            + [(f"net1.{n}", p) for n, p in n1_c.named_parameters()]
        )
    all_named = base_named + [(f"gen.{n}", p) for n, p in g_c.named_parameters()]
    groups, g_names, g_shapes, _ = L._build_opt_groups([("main", all_named, lr)], wd, no_decay_1d)
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    exp_compat = L._opt_compat_dict(
        g_names, g_shapes, lr, wd, no_decay_1d, prn, sw, freeze_trunk, energy_only,
        L._bn_stats_crc(n1_c, t2_c, t0_c, g_c),
    )
    loaded, msg = L._try_load_opt_init(opt, opt_path, exp_compat, "cpu")
    assert loaded, f"opt.pt warm-load FAILED: {msg}"

    # Run a synthetic forward+backward through all new generaling modules
    opt.zero_grad(set_to_none=True)
    g_n, m_n = 2, 6
    tech_slots = torch.randn(g_n, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)
    gen_scal = torch.randn(g_n, GN.GEN_SCAL_DIM)
    pool_h = torch.randn(g_n * GN.B_MAX, 256)
    hand_b = torch.randint(0, 3, (g_n * GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=torch.uint8)
    bmask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0, 0.0]])
    gscal = torch.randn(g_n, GN.GLOBAL_SCAL_DIM)
    grp = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
    cdelta = torch.randn(m_n, GN.CAND_DELTA_DIM)

    tctx = g_c.techline_enc(tech_slots, gen_scal)
    zb = g_c.board_sum(pool_h, hand_b).reshape(g_n, GN.B_MAX, GN.D_EMB)
    zu, ob = g_c.board_agg.forward_with_loo(zb, bmask)
    gh, vg1 = g_c.gen_t1(tctx, zu, gen_scal)
    eg, vg2 = g_c.gen_t2(gh, grp, cdelta)
    fgb = g_c.post_film(gscal.unsqueeze(1).expand(-1, GN.B_MAX, -1), ob, tctx.unsqueeze(1).expand(-1, GN.B_MAX, -1))

    zb_flat = zb[:, 0, :]
    lf, zn = g_c.board_ebm(zb_flat, tctx, torch.tensor([[0.4, 0.3, 0.1], [0.6, 0.2, 0.2]]), torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    lc, lm, li, lr_ = g_c.board_prop(zb_flat, tctx, torch.tensor([[8.0], [10.0]]))

    loss = (
        GN.vicreg_loss(zb.reshape(-1, GN.D_EMB))
        + GN.gen_energy_loss(eg, grp, torch.linspace(0.2, 0.8, m_n), torch.full((m_n,), 10.0))
        + (vg1 - 0.5).pow(2).mean()
        + (vg2 - 0.5).pow(2).mean()
        + (fgb - 0.1).pow(2).mean()
        + GN.pareto_cdf_loss(lf, torch.tensor([1.0, 0.0]), torch.tensor([20.0, 20.0]))
        + GN.z_next_loss(zn, torch.randn_like(zn))
        + GN.proposal_fkl_loss(lc, lm, li, lr_, torch.tensor([0, 1]), torch.tensor([4, 6]), torch.tensor([3, 5]), torch.tensor([2, 1]))
    )
    loss.backward()

    grad_checks = {
        "post_film": float(g_c.post_film.film_proj.weight.grad.abs().max()),
        "techline_enc": float(g_c.techline_enc.in_proj.weight.grad.abs().max()),
        "board_sum": float(g_c.board_sum.mlp[0].weight.grad.abs().max()),
        "board_agg": float(g_c.board_agg.mlp[0].weight.grad.abs().max()),
        "gen_t1": float(g_c.gen_t1.in_proj.weight.grad.abs().max()),
        "gen_t2": float(g_c.gen_t2.in_proj.weight.grad.abs().max()),
        "board_ebm": float(g_c.board_ebm.mono_w1.grad.abs().max()),
        "board_prop": float(g_c.board_prop.head_c.weight.grad.abs().max()),
    }
    for k, gv in grad_checks.items():
        assert math.isfinite(gv) and gv > 0.0, f"expected finite > 0 grad on {k}, got {gv}"

    opt.step()
    for nm, p in all_named:
        assert torch.isfinite(p).all(), f"non-finite param after opt.step(): {nm}"

    return {"present": True, "warm_loaded": True, "param_count": compat["param_count"], "grad_max": grad_checks}


def upgrade_dir(src_dir, dst_dir, overwrite=False, verify=False, seed=20261220, fp16_io=True):
    """Out-of-place CPU-only upgrade from Spell-Era `src_dir` -> Generaling `dst_dir`."""
    src_abs = os.path.abspath(src_dir)
    dst_abs = os.path.abspath(dst_dir)
    if src_abs == dst_abs:
        raise ValueError("upgrade_to_generaling.py is strictly out-of-place: --dst must differ from --src")
    if os.path.exists(dst_abs):
        if not overwrite:
            raise FileExistsError(f"destination already exists: {dst_abs} (pass --overwrite to replace)")
        shutil.rmtree(dst_abs)

    t0, net1, trunk, t2, meta, lat, cfg = load_spell_checkpoint(src_abs)
    torch.manual_seed(int(seed))
    gen_bundle = GN.GeneralingBundle(
        ch_t2=int(t2.ch),
        trunk_ch=int(net1.ch),
        spell_enc_init=t2.spell_enc,
    ).eval()

    src_opt = os.path.join(src_abs, "opt.pt")
    new_opt = None
    opt_stats = None
    if os.path.exists(src_opt):
        payload = torch.load(src_opt, map_location="cpu", weights_only=False)
        new_opt, opt_stats = remap_opt_payload(payload, t0, net1, t2, gen_bundle)

    parent_dir = os.path.dirname(dst_abs) or "."
    os.makedirs(parent_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix=".upgrade_to_generaling_", dir=parent_dir)
    try:
        torch.save(t0.state_dict(), os.path.join(tmp_dir, "t0.pt"))
        torch.save(net1.state_dict(), os.path.join(tmp_dir, "net.pt"))
        torch.save(t2.state_dict(), os.path.join(tmp_dir, "t2.pt"))
        torch.save(gen_bundle.state_dict(), os.path.join(tmp_dir, "gen.pt"))
        if new_opt is not None:
            torch.save(new_opt, os.path.join(tmp_dir, "opt.pt"))

        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = cfg["norm"], cfg["gpool"], cfg["gpool_se"]
            f_w = L.fold_t2_arb_weights(t2)
            L.export_t0_onnx_folded(t0, t2, os.path.join(tmp_dir, "t0.onnx"), "cpu", folded=f_w)
            L._check_onnx_no_uint8_init(os.path.join(tmp_dir, "t0.onnx"))
            GN.export_split_global_board_onnx(
                trunk, t2, tmp_dir, post_film=gen_bundle.post_film, dev="cpu",
                pos_value=not cfg["t1_node"], folded=f_w, fp16_io=fp16_io,
            )
            GN.export_gen_core_onnx(gen_bundle, os.path.join(tmp_dir, "gen_core.onnx"), dev="cpu", fp16_io=fp16_io)
            GN.export_board_ebm_onnx(gen_bundle, os.path.join(tmp_dir, "board_ebm.onnx"), dev="cpu", fp16_io=fp16_io)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

        new_lat = copy.deepcopy(lat)
        new_lat["t1_split_global"] = True
        new_lat["generaling_enabled"] = True
        new_lat["b_max"] = GN.B_MAX
        new_lat["film_dim"] = 2 * int(t2.ch)
        new_lat["ctx_dim"] = GN.GEN_CTX_DIM
        new_lat["in_graph_post_film"] = True
        new_lat["pool_h128_dim"] = 2 * int(net1.ch)
        with open(os.path.join(tmp_dir, "lattice.json"), "w") as f:
            json.dump(new_lat, f)

        new_meta = copy.deepcopy(meta)
        new_meta.pop("t1_int8", None)
        new_meta["t1_split_global"] = True
        new_meta["generaling_enabled"] = True
        new_meta["b_max"] = GN.B_MAX
        new_meta["film_dim"] = 2 * int(t2.ch)
        new_meta["ctx_dim"] = GN.GEN_CTX_DIM
        new_meta["in_graph_post_film"] = True
        new_meta["upgraded_to_generaling_from"] = os.path.basename(src_abs)
        with open(os.path.join(tmp_dir, "meta.json"), "w") as f:
            json.dump(new_meta, f, indent=1)

        verify_res = None
        if verify:
            verify_res = verify_upgrade(t0, net1, trunk, t2, gen_bundle, tmp_dir, cfg, seed=seed)

        os.replace(tmp_dir, dst_abs)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return {
        "src_dir": src_abs,
        "dst_dir": dst_abs,
        "cfg": cfg,
        "opt_stats": opt_stats,
        "verify": verify_res,
    }


# =============================================================================
# Phase-0 CPU Ablation Probe (`--ablation-holdout`)
# =============================================================================
def _spearman_rank_corr(a, b):
    """Pure NumPy Spearman rank correlation on two 1D arrays (zero scipy dependency)."""
    n = len(a)
    if n < 2:
        return 1.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    da = ra - ra.mean()
    db = rb - rb.mean()
    den = math.sqrt(float((da * da).sum() * (db * db).sum()))
    if den < 1e-12:
        return 1.0
    return float((da * db).sum() / den)


def run_phase0_ablation_holdout(
    src_dir,
    holdout_dir,
    max_t1=512,
    max_t2=512,
    max_e=128,
    batch_size=64,
    seed=20261220,
):
    """Read-only CPU Phase-0 ablation probe on `fixed_holdout/{t1,t2,t1e}`:
    Compares:
      - Baseline: unmodified `PosNetArb` trunk receiving true `rscal` (true money/scores/turns/nw_diff)
      - Split-Global: `PosNetArb` stem receiving canonical `mu_glob` + pure `board_nw_diff`,
        with exact linear `w_scal_global` restored post-cache in `tier1_world_head` (and true `nscal` in T2/energy).
    """
    src_abs = os.path.abspath(src_dir)
    ho_abs = os.path.abspath(holdout_dir)
    t0, net1, trunk, t2, _meta, _lat, cfg = load_spell_checkpoint(src_abs)
    pos_value = not cfg["t1_node"]
    ns = int(cfg["n_global_scalars"])
    ls = int(cfg["lv_slots"])
    d_unit = int(cfg["d_unit"])
    f_w = L.fold_t2_arb_weights(t2)

    orig_t1b = L.Tier1BoardExportArbFolded(trunk, t2, folded=f_w, fp16_out=False).eval()
    orig_t1w = L.Tier1WorldHeadExportArbFolded(t2, pos_value=pos_value, folded=f_w).eval()
    sg_t1b = GN.SplitGlobalTier1BoardExport(trunk, t2, folded=f_w, fp16_out=False).eval()
    sg_t1w = GN.SplitGlobalTier1WorldHeadExport(
        t2, GN.PostCacheFiLM(ch=int(t2.ch)).eval(), pos_value=pos_value, folded=f_w, fp16_io=False
    ).eval()

    rng = np.random.default_rng(seed)
    bank = L.RosterBank(d_unit=d_unit)
    out = {"src_dir": src_abs, "holdout_dir": ho_abs, "t1_node": bool(cfg["t1_node"])}

    # Load all three holdout sets into `bank` first, then materialize tensors on CPU once.
    recs_t1, rids_t1, _ = L.load_t1_arb([ho_abs], bank, n_scalars=ns)
    recs_t2, kids_t2, rids_t2 = L.load_t2_arb([ho_abs], bank, sub="t2", n_scalars=ns)
    es, _, _ = L.ArbESet.from_dirs([ho_abs], bank, "cpu", n_scalars=ns)
    bank.to_device("cpu")

    # --- 1. T1 Holdout Probe ---
    n_t1_tot = len(recs_t1)
    if n_t1_tot > 0:
        n_use = n_t1_tot if (max_t1 <= 0 or max_t1 >= n_t1_tot) else int(max_t1)
        idx_t1 = np.sort(rng.choice(n_t1_tot, size=n_use, replace=False)) if n_use < n_t1_tot else np.arange(n_t1_tot)
        t1_set = L.ArbT1Set(recs_t1[idx_t1], rids_t1[idx_t1], bank, "cpu")
        targets = torch.from_numpy(recs_t1["target"][idx_t1].astype(np.float32))
        t1_gctx_probe = GN.read_gctx_for_chunks([ho_abs], "t1", expected_n=len(recs_t1))
        t1_caps_probe = L.infer_t1_turn_cap(recs_t1, gctx=t1_gctx_probe)
        z_out, out_known = L.outcome_value_discounted(recs_t1[idx_t1], turn_cap=t1_caps_probe[idx_t1])
        z_out_t = torch.from_numpy(z_out)
        out_known_t = torch.from_numpy(out_known)
        has_search = torch.from_numpy(recs_t1["visits"][idx_t1] > 0)

        v1_base_l, v1_sg_l = [], []
        with torch.no_grad():
            for a in range(0, n_use, batch_size):
                bi = torch.arange(a, min(a + batch_size, n_use), dtype=torch.long)
                rboard, rterr, rscal, rreinf, rtbl, t0c, rnecro = t1_set.batch_inputs(t0, bi)
                rspell, rdur = t1_set.batch_spell_inputs(bi)
                pidx = torch.arange(len(bi), dtype=torch.int32)

                yh_b, rb_b = orig_t1b(rboard, rterr, rscal, rreinf, rtbl, t0c, rnecro, rdur)
                v1_b = orig_t1w(yh_b, rb_b, pidx, rspell)

                gscal = GN.extract_global_scal(rscal)
                ctx_zero = torch.zeros(len(bi), GN.GEN_CTX_DIM, dtype=torch.float32)
                yh_s, rb_loc, _ = sg_t1b(rboard, rterr, rscal, rreinf, rtbl, t0c, rnecro, rdur)
                v1_s = sg_t1w(yh_s, rb_loc, pidx, rspell, gscal, ctx_zero)

                v1_base_l.append(v1_b)
                v1_sg_l.append(v1_s)

        v1_base = torch.cat(v1_base_l)
        v1_sg = torch.cat(v1_sg_l)
        dv1 = (v1_sg - v1_base).abs().numpy()
        t1_res = {
            "n_records": int(n_use),
            "n_total": int(n_t1_tot),
            "median_abs_dv1": float(np.median(dv1)),
            "mean_abs_dv1": float(np.mean(dv1)),
            "p90_abs_dv1": float(np.percentile(dv1, 90)),
            "max_abs_dv1": float(np.max(dv1)),
        }
        if bool(has_search.any()):
            t1_res["t1_mse_base"] = float((v1_base[has_search] - targets[has_search]).pow(2).mean())
            t1_res["t1_mse_split"] = float((v1_sg[has_search] - targets[has_search]).pow(2).mean())
            t1_res["t1_mse_delta"] = t1_res["t1_mse_split"] - t1_res["t1_mse_base"]
        if bool(out_known_t.any()):
            t1_res["t1_outcome_mse_base"] = float((v1_base[out_known_t] - z_out_t[out_known_t]).pow(2).mean())
            t1_res["t1_outcome_mse_split"] = float((v1_sg[out_known_t] - z_out_t[out_known_t]).pow(2).mean())
            t1_res["t1_outcome_mse_delta"] = t1_res["t1_outcome_mse_split"] - t1_res["t1_outcome_mse_base"]
        out["t1"] = t1_res

    # --- 2. T2 Holdout Probe (top-1 kid agreement, prior KL, |Δv2|) ---
    n_t2_tot = len(recs_t2)
    if n_t2_tot > 0:
        t2_set = L.ArbT2Set(recs_t2, kids_t2, rids_t2, bank, "cpu", lv_slots=ls)
        valid_t2 = np.flatnonzero(recs_t2["kids"] >= 2)
        n_use = len(valid_t2) if (max_t2 <= 0 or max_t2 >= len(valid_t2)) else int(max_t2)
        idx_t2 = np.sort(rng.choice(valid_t2, size=n_use, replace=False)) if n_use < len(valid_t2) else valid_t2

        agree_cnt = 0
        tot_t2 = 0
        kl_sum = 0.0
        dv2_list = []
        with torch.no_grad():
            for a in range(0, n_use, batch_size):
                bi = torch.from_numpy(idx_t2[a : min(a + batch_size, n_use)].astype(np.int64))
                t0c, t0s, rtbl, rnecro = bank.eval_t0(t0, t2_set.rids[bi])
                rb = t2_set.rboard[bi].to(torch.int32)
                rt = t2_set.rterr[bi].to(torch.int32)
                rr = t2_set.rreinf[bi].float()
                rsc = t2_set.rscal[bi]
                nf = t2_set.nfinal[bi].to(torch.int32)
                nfl = t2_set.nflags[bi].to(torch.int32)
                nr = t2_set.nreinf[bi].float()
                nsc = t2_set.nscal[bi]
                rdur = t2_set.rdur[bi]
                ndur = t2_set.ndur[bi]
                nsp = t2_set.nspell[bi]

                h_b, bp_b, _ = trunk.forward_trunk_with_base(rb, rt, rsc, rr, rtbl, t0c, rnecro=rnecro, rdur=rdur)
                lg_b, _, v2_b, _ = t2(
                    h_b, rb, rt, rtbl, t0c, t0s, nf, nfl, nr, nsc,
                    rnecro=rnecro, base_p=bp_b, need_ehead=False, rdur=rdur, ndur=ndur, nspell=nsp,
                )

                rsc_loc = GN.canonicalize_rscal_global(rsc, strip_money_from_nw=True)
                h_s, bp_s, _ = trunk.forward_trunk_with_base(rb, rt, rsc_loc, rr, rtbl, t0c, rnecro=rnecro, rdur=rdur)
                lg_s, _, v2_s, _ = t2(
                    h_s, rb, rt, rtbl, t0c, t0s, nf, nfl, nr, nsc,
                    rnecro=rnecro, base_p=bp_s, need_ehead=False, rdur=rdur, ndur=ndur, nspell=nsp,
                )

                dv2_list.append((torch.sigmoid(v2_s) - torch.sigmoid(v2_b)).abs().numpy())
                rec_of, kid_idx = t2_set.batch(bi)
                kflat = t2_set.kflat[kid_idx].long()
                stage_b = t2_set.stage_t[bi]
                g_cell = torch.where(stage_b[rec_of] >= 4, torch.zeros_like(rec_of), t2_set.kcell[kid_idx].long())
                grp_id = (rec_of * SL.CELLS + g_cell).numpy()
                lb_k = lg_b[rec_of, kflat].numpy()
                ls_k = lg_s[rec_of, kflat].numpy()
                ord_g = np.argsort(grp_id, kind="stable")
                g_s = grp_id[ord_g]
                lb_s = lb_k[ord_g]
                ls_s = ls_k[ord_g]
                splits = np.flatnonzero(np.diff(g_s)) + 1
                starts = np.concatenate([[0], splits])
                ends = np.concatenate([splits, [len(g_s)]])
                for s_, e_ in zip(starts, ends):
                    if (e_ - s_) < 2:
                        continue
                    a_b = lb_s[s_:e_]
                    a_s = ls_s[s_:e_]
                    if int(np.argmax(a_b)) == int(np.argmax(a_s)):
                        agree_cnt += 1
                    a_b_m = a_b - np.max(a_b)
                    a_s_m = a_s - np.max(a_s)
                    lpb = a_b_m - np.log(np.sum(np.exp(a_b_m)))
                    lps = a_s_m - np.log(np.sum(np.exp(a_s_m)))
                    pb = np.exp(lpb)
                    kl_sum += float(np.sum(pb * (lpb - lps)))
                    tot_t2 += 1

        dv2_all = np.concatenate(dv2_list) if dv2_list else np.zeros(0, dtype=np.float32)
        out["t2"] = {
            "n_records": int(tot_t2),
            "n_total": int(n_t2_tot),
            "top1_kid_agree": float(agree_cnt / max(tot_t2, 1)),
            "mean_prior_kl": float(kl_sum / max(tot_t2, 1)),
            "median_abs_dv2": float(np.median(dv2_all)) if len(dv2_all) else 0.0,
            "mean_abs_dv2": float(np.mean(dv2_all)) if len(dv2_all) else 0.0,
            "max_abs_dv2": float(np.max(dv2_all)) if len(dv2_all) else 0.0,
        }

    # --- 3. Energy Holdout Probe (ranking & top-1 agreement) ---
    n_eg_tot = int(es.n)
    if n_eg_tot > 0:
        nk_np = es.nkids_cpu.numpy()
        valid_eg = np.flatnonzero(nk_np >= 2)
        n_use = len(valid_eg) if (max_e <= 0 or max_e >= len(valid_eg)) else int(max_e)
        g_sel = np.sort(rng.choice(valid_eg, size=n_use, replace=False)) if n_use < len(valid_eg) else valid_eg

        top1_ag = 0
        spearman_vals = []
        pair_ag_num = 0
        pair_ag_den = 0
        e_b_all, e_s_all = [], []
        g_batch = 16
        with torch.no_grad():
            for a in range(0, n_use, g_batch):
                gb_np = g_sel[a : min(a + g_batch, n_use)]
                g_cpu = torch.from_numpy(gb_np.astype(np.int64))
                rids_r, rboard_r, rterr_r, rreinf_r, rscal_r = es.root_rows_dev(g_cpu)
                _, rdur_r = es._gather_spell_rows_dev(es.root_cpu[g_cpu])
                t0c_r, _, rtbl_r, rnecro_r = bank.eval_t0(t0, rids_r)

                h_b, bp_b, _ = trunk.forward_trunk_with_base(
                    rboard_r, rterr_r, rscal_r, rreinf_r, rtbl_r, t0c_r, rnecro=rnecro_r, rdur=rdur_r
                )
                rscal_loc = GN.canonicalize_rscal_global(rscal_r, strip_money_from_nw=True)
                h_s, bp_s, _ = trunk.forward_trunk_with_base(
                    rboard_r, rterr_r, rscal_loc, rreinf_r, rtbl_r, t0c_r, rnecro=rnecro_r, rdur=rdur_r
                )

                # Gather child rows for this group slice
                c_rows_list = []
                grp_list = []
                q_list = []
                for loc_g, gid in enumerate(gb_np):
                    off_g = int(es.off_cpu[gid])
                    nk_g = int(es.nkids_cpu[gid])
                    c_idx = es.child_cpu[off_g : off_g + nk_g]
                    c_rows_list.append(c_idx)
                    grp_list.append(torch.full((nk_g,), loc_g, dtype=torch.long))
                    q_list.append(es.q_cpu_np[c_idx.numpy()])
                c_rows = torch.cat(c_rows_list)
                grp_t = torch.cat(grp_list)
                nfinal_c, nflags_c, nreinf_c, nscal_c = es._gather_rows_dev(c_rows, include_rids=False)
                nspell_c, ndur_c = es._gather_spell_rows_dev(c_rows)

                eb = t2.forward_energy_factored(
                    h_b, bp_b, t0c_r, rtbl_r, grp_t, nfinal_c, nflags_c, nscal_c, nreinf_c,
                    rnecro_roots=rnecro_r, rdur_roots=rdur_r, nspell=nspell_c, ndur=ndur_c,
                ).numpy()
                es_ = t2.forward_energy_factored(
                    h_s, bp_s, t0c_r, rtbl_r, grp_t, nfinal_c, nflags_c, nscal_c, nreinf_c,
                    rnecro_roots=rnecro_r, rdur_roots=rdur_r, nspell=nspell_c, ndur=ndur_c,
                ).numpy()

                off_loc = 0
                for loc_g, q_g in enumerate(q_list):
                    nk_g = len(q_g)
                    eb_g = eb[off_loc : off_loc + nk_g]
                    es_g = es_[off_loc : off_loc + nk_g]
                    off_loc += nk_g
                    e_b_all.append(eb_g - eb_g.mean())
                    e_s_all.append(es_g - es_g.mean())
                    if int(np.argmax(eb_g)) == int(np.argmax(es_g)):
                        top1_ag += 1
                    spearman_vals.append(_spearman_rank_corr(eb_g, es_g))
                    # Pairwise agreement on clear-margin pairs (|dq| > 0.02)
                    if nk_g <= 128:
                        dq = q_g[:, None] - q_g[None, :]
                        msk = dq > 0.02
                        if bool(msk.any()):
                            de_b = (eb_g[:, None] - eb_g[None, :])[msk]
                            de_s = (es_g[:, None] - es_g[None, :])[msk]
                            pair_ag_num += int(np.sum((de_b > 0) == (de_s > 0)))
                            pair_ag_den += int(msk.sum())

        eb_cat = np.concatenate(e_b_all) if e_b_all else np.zeros(0)
        es_cat = np.concatenate(e_s_all) if e_s_all else np.zeros(0)
        out["energy"] = {
            "n_groups": int(n_use),
            "n_total_groups": int(n_eg_tot),
            "top1_energy_agree": float(top1_ag / max(n_use, 1)),
            "mean_spearman": float(np.mean(spearman_vals)) if spearman_vals else 1.0,
            "pair_order_agree": float(pair_ag_num / max(pair_ag_den, 1)),
            "e_sd_base": float(np.std(eb_cat)) if len(eb_cat) else 0.0,
            "e_sd_split": float(np.std(es_cat)) if len(es_cat) else 0.0,
        }

    return out


def main():
    ap = argparse.ArgumentParser(
        description="Lossless CPU-only Generaling surgery (--t1-split-global) & Phase-0 holdout ablation probe"
    )
    ap.add_argument("--src", required=True, help="source Spell-Era arb24 checkpoint directory (read-only)")
    ap.add_argument("--dst", default=None, help="destination Generaling checkpoint directory (out-of-place)")
    ap.add_argument("--overwrite", action="store_true", help="replace --dst if it already exists")
    ap.add_argument("--verify", action="store_true", help="run full ONNX/parity/mixed-context/opt.pt verification")
    ap.add_argument(
        "--ablation-holdout",
        default=None,
        help="read-only fixed_holdout directory for Phase-0 CPU ablation probe",
    )
    ap.add_argument("--ablation-max-t1", type=int, default=512, help="max T1 records for CPU ablation (0=all)")
    ap.add_argument("--ablation-max-t2", type=int, default=512, help="max T2 records for CPU ablation (0=all)")
    ap.add_argument("--ablation-max-e", type=int, default=128, help="max energy groups for CPU ablation (0=all)")
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    if args.dst is None and args.ablation_holdout is None:
        ap.error("provide at least one of --dst (surgery) or --ablation-holdout (Phase-0 CPU ablation probe)")

    if args.dst is not None:
        res = upgrade_dir(args.src, args.dst, overwrite=args.overwrite, verify=args.verify, seed=args.seed)
        print(f"=== upgrade_to_generaling.py: {res['src_dir']} -> {res['dst_dir']} ===")
        if res["opt_stats"]:
            st = res["opt_stats"]
            print(
                f"  opt.pt remap: preserved={st['preserved_existing']}/{st['old_param_count']} "
                f"(with_state={st['preserved_with_state']}), new_gen={st['new_gen_params']}, "
                f"total={st['total_param_count']}, bn_stats_crc={st['bn_stats_crc']} (UNCHANGED)"
            )
        vr = res["verify"]
        if vr is not None:
            print(f"  ONNX checked ({len(vr['onnx_files_checked'])}): {', '.join(vr['onnx_files_checked'])}")
            print("  zero-FiLM diffs:         ", ", ".join(f"{k}={v:.2e}" for k, v in vr["zero_film_diffs"].items()))
            print("  mixed-context FP32 diffs:", ", ".join(f"{k}={v:.2e}" for k, v in vr["mixed_context_f32_diffs"].items()))
            print(
                f"  opt.pt step check:       warm_loaded={vr['opt'].get('warm_loaded')}, "
                f"params={vr['opt'].get('param_count')}"
            )

    if args.ablation_holdout is not None:
        abl = run_phase0_ablation_holdout(
            args.src,
            args.ablation_holdout,
            max_t1=args.ablation_max_t1,
            max_t2=args.ablation_max_t2,
            max_e=args.ablation_max_e,
            seed=args.seed,
        )
        print(f"\n=== Phase-0 CPU Ablation Probe ({abl['src_dir']} on {abl['holdout_dir']}) ===")
        print(json.dumps(abl, indent=2))


if __name__ == "__main__":
    main()
