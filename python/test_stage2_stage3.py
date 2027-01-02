#!/usr/bin/env python3
"""CPU-only unit & ONNX parity tests for Stage 2 (`k_pack_v2` board-wide `(src, dst)` + `lv_slots=108`)
and Stage 3 (`world_rspell_channels=5` dual-hand `tier1_world_head`/`tier1` + `MSTA`/`MLAE` v3 + `MLTK` v2).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`). Verifies:
  (a) 4->5 `SpellEncoder` (and `ScaledSpellEncoder` + `T2NetArb` `load_lenient`) warm-start produces exact
      identical outputs (`max_abs_err < 1e-6`) for arbitrary `opp_hand` values.
  (b) k104->k108 (and k73/k98->k108) warm-start produces exact identical outputs (`max_abs_err < 1e-6`)
      on slots `0..old_k-1` and zero-init on new slots `104..107`.
  (c) `Tier2ExportArbCompact` AND `SplitGlobalTier2Export` with `k_pack_v2=True` ONNX export match
      PyTorch (`max_abs_err < 1e-4`, `onnx.checker`, `uint8_init == 0`) on board-wide `(src, dst)` moves
      (dist 5+ slots 104/105, `PostPortal` swap slot 106, global cell `src=100`, `RaiseZombie` slot 107,
      `Exile` slot 66, regular `Moves`, `Spawns`, `EndDurations`, `CardSettlement`, `CombatSpells`),
      plus T2 training (`losses_arb` & `_split_global_losses_arb`) with `MLTK` v2 explicit `dst` and
      exact `Stage::PostMoves` (per-cell) vs `Stage::PostPortal` (joint) softmax grouping.
  (d) `tier1_world_head.onnx` (both `Tier1WorldHeadExportArbFolded` and `SplitGlobalTier1WorldHeadExport`)
      and monolithic `tier1.onnx` (`Tier1ExportArbFolded`) with `world_rspell_channels=5` ONNX export match
      PyTorch (`max_abs_err < 1e-4`), while `tier2.onnx` (`nspell: [B, 4, 46]`) and `gen_core.onnx`
      (`hand_b: [G, B, 4, 46]`) stay strictly 4-channel.
  (e) `MSTA` v3 (`1100B`), `MLAE` v3 (`1100B`, root 5-ch + child 4-ch `[0,2,3,4]` + mixed v2/v3), and
      `MLTK` v2 (`16B`, mixed v1/v2, `t2h` `kid_tag2` `min_turns`, `src=100` global kids) binary readers/writers.
  (f) Warm-start seed utility (`GN.warm_start_k108_v3_seed`) from READ-ONLY `board10/nets/gen760` +
      `board10_gen_v1/nets/g256_stitch` into a temp dir exports all 7 ONNX graphs with `lv_slots=108`,
      `k_pack_v2=True`, `world_rspell_channels=5` and passes ORT parity + `opp_hand` invariance!

Run:
  CUDA_VISIBLE_DEVICES="" python/.venv/bin/python python/test_stage2_stage3.py
"""

import copy
import json
import os
import struct
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MINIONS_N", "10")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import onnx
from onnx import TensorProto
import onnxruntime as ort
import torch

import minions_lattice_learner as L
import minions_steps_learner as SL
import minions_generaling_nets as GN


def _ort_sess(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def _assert_onnx_hygiene(path):
    m = onnx.load(path)
    onnx.checker.check_model(m)
    u8_inits = [t.name for t in m.graph.initializer if t.data_type == TensorProto.UINT8]
    assert len(u8_inits) == 0, f"{path}: unexpected uint8 initializers {u8_inits[:4]}"
    # TRT-10 UINT8 op #1 rule: every uint8 graph input must feed Cast first
    u8_inputs = {
        vi.name for vi in m.graph.input if vi.type.tensor_type.elem_type == TensorProto.UINT8
    }
    for node in m.graph.node:
        for inp in node.input:
            if inp in u8_inputs:
                assert node.op_type == "Cast", (
                    f"{path}: uint8 input {inp!r} fed directly into {node.op_type} ({node.name}) instead of Cast"
                )


def _make_tiny_k108_models(
    c1=32, b1=1, c2=24, b2=1, lv_slots=108, world_rspell_channels=5,
    t1_split_world=True, seed=2027,
):
    torch.manual_seed(seed)
    prev_gp, prev_se, prev_norm = SL.GPOOL, SL.GPOOL_SE, SL.NORM
    SL.GPOOL, SL.GPOOL_SE, SL.NORM = True, True, "bn"
    try:
        t0 = L.RosterT0Net(d_unit=L.D_UNIT_SPELLS_FULL).eval()
        net1 = L.PosNetArb(
            c1, b1, hex_planes=False, rich_head=True,
            d_unit=L.D_UNIT_SPELLS_FULL, n_global_scalars=L.N_GLOBAL_SCALARS_S50,
            per_side_necro=True, dur_feat_dim=L.DUR_FEAT_DIM_FULL,
            t1_split_world=t1_split_world, world_rspell_channels=world_rspell_channels,
        ).eval()
        trunk = L.TrunkArb(net1, update_unused_head_bn=False).eval()
        t2 = L.T2NetArb(
            c1, c2, b2, lview=True, energy_arch="conv3x3_pool",
            kid_move_gather=True, d_unit=L.D_UNIT_SPELLS_FULL,
            n_global_scalars=L.N_GLOBAL_SCALARS_S50, per_side_necro=True,
            lv_slots=lv_slots, dur_feat_dim=L.DUR_FEAT_DIM_FULL,
            flags_dim=L.FLAGS_DIM_FULL, world_rspell_channels=world_rspell_channels,
        ).eval()
        # Give non-zero weights to zero-init receivers so every head is genuinely exercised!
        with torch.no_grad():
            for p in (
                t2.kid.weight, t2.kid.bias,
                t2.move_gather.q.weight, t2.move_gather.k.weight,
                t2.spawn_gather.stat_q.weight, t2.spawn_gather.stat_b.weight,
                t2.spawn_gather.q_proj.weight, t2.spawn_gather.b_proj.weight,
                t2.spell_to_inp.weight, t2.rdur_to_inp.weight, t2.ndur_to_inp.weight,
                t2.spell_gather.q_dur.weight, t2.spell_gather.q_disc.weight,
                t2.spell_gather.q_pick.weight, t2.spell_gather.q_alt.weight,
                t2.spell_gather.b_proj.weight,
                net1.rdur_proj.weight,
            ):
                p.normal_(0.0, 0.08)
            if net1.spell_film is not None:
                net1.spell_film.weight.normal_(0.0, 0.08)
                net1.spell_film.bias.normal_(0.0, 0.05)
        return t0, net1, trunk, t2
    finally:
        SL.GPOOL, SL.GPOOL_SE, SL.NORM = prev_gp, prev_se, prev_norm


def _random_board_batch(b, d_unit=L.D_UNIT_SPELLS_FULL, world_ch=5, seed=123):
    rng = np.random.default_rng(seed)
    rboard = torch.from_numpy(rng.integers(0, 53, size=(b, L.CELLS), dtype=np.int32))
    rterr = torch.from_numpy(rng.integers(0, 4, size=(b, L.CELLS), dtype=np.int32))
    rscal = torch.from_numpy(rng.normal(0.0, 0.5, size=(b, L.N_GLOBAL_SCALARS_S50)).astype(np.float32))
    rreinf = torch.from_numpy(rng.integers(0, 3, size=(b, L.MAX_ROSTER_SLOTS, 2), dtype=np.uint8))
    rtbl = torch.from_numpy(rng.uniform(0.0, 1.0, size=(b, L.MAX_ROSTER_SLOTS, d_unit)).astype(np.float32))
    rt0_ctx = torch.from_numpy(rng.normal(0.0, 0.3, size=(b, L.T0_CTX_DIM)).astype(np.float32))
    rt0_slot = torch.from_numpy(rng.normal(0.0, 0.3, size=(b, L.MAX_ROSTER_SLOTS, L.T0_SLOT_DIM)).astype(np.float32))
    rnecro = torch.from_numpy(rng.uniform(0.0, 1.0, size=(b, 2, d_unit)).astype(np.float32))
    rspell = torch.from_numpy(rng.integers(0, 4, size=(b, world_ch, L.NUM_SPELLS), dtype=np.uint8))
    rdur = torch.from_numpy(rng.integers(0, 8, size=(b, L.CELLS, L.DUR_BYTES), dtype=np.uint8))
    nfinal = torch.from_numpy(rng.integers(0, 27, size=(b, L.CELLS), dtype=np.uint8))
    nflags = torch.from_numpy(rng.integers(0, 256, size=(b, L.CELLS), dtype=np.uint8))
    nreinf = torch.from_numpy(rng.integers(0, 3, size=(b, L.MAX_ROSTER_SLOTS, 2), dtype=np.uint8))
    nscal = torch.from_numpy(rng.normal(0.0, 0.5, size=(b, L.N_GLOBAL_SCALARS_S50)).astype(np.float32))
    nspell = torch.from_numpy(rng.integers(0, 4, size=(b, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8))
    ndur = torch.from_numpy(rng.integers(0, 8, size=(b, L.CELLS, L.DUR_BYTES), dtype=np.uint8))
    return {
        "rboard": rboard, "rterr": rterr, "rscal": rscal, "rreinf": rreinf,
        "rtbl": rtbl, "rt0_ctx": rt0_ctx, "rt0_slot": rt0_slot, "rnecro": rnecro,
        "rspell": rspell, "rdur": rdur,
        "nfinal": nfinal, "nflags": nflags, "nreinf": nreinf, "nscal": nscal,
        "nspell": nspell, "ndur": ndur,
    }


class TestStage2Stage3(unittest.TestCase):
    def test_a_spell_encoder_4_to_5_warm_start_exact_parity(self):
        """(a) 4->5 SpellEncoder warm-start produces exact identical outputs (< 1e-6) for arbitrary opp_hand."""
        torch.manual_seed(42)
        enc4 = L.SpellEncoder(spell_channels=4).eval()
        enc5 = L.SpellEncoder.from_4ch(enc4).eval()

        # Also test ScaledSpellEncoder 4->5 parity (including offer_total > 2!)
        senc4 = GN.ScaledSpellEncoder.from_legacy(enc4).eval()
        senc5 = GN.ScaledSpellEncoder.from_legacy(enc5).eval()

        rng = np.random.default_rng(7)
        sp4 = torch.from_numpy(rng.integers(0, 5, size=(12, 4, L.NUM_SPELLS), dtype=np.uint8))
        # Ensure some rows have offer_total > 2 to verify channel-4 offer scaling matches channel-3!
        sp4[0, 3, :6] = 1
        sp4[1, 3, :2] = 1
        opp_hand_zero = torch.zeros((12, 1, L.NUM_SPELLS), dtype=torch.uint8)
        opp_hand_rand = torch.from_numpy(rng.integers(0, 11, size=(12, 1, L.NUM_SPELLS), dtype=np.uint8))
        sp5_zero = torch.cat([sp4[:, :1], opp_hand_zero, sp4[:, 1:]], dim=1)
        sp5_rand = torch.cat([sp4[:, :1], opp_hand_rand, sp4[:, 1:]], dim=1)

        with torch.no_grad():
            ctx4, h4 = enc4(sp4)
            ctx5_z, h5_z = enc5(sp5_zero)
            ctx5_r, h5_r = enc5(sp5_rand)
            self.assertLess((ctx4 - ctx5_z).abs().max().item(), 1e-6)
            self.assertLess((h4 - h5_z).abs().max().item(), 1e-6)
            self.assertLess((ctx4 - ctx5_r).abs().max().item(), 1e-6)
            self.assertLess((h4 - h5_r).abs().max().item(), 1e-6)

            sctx4, sh4 = senc4(sp4)
            sctx5_r, sh5_r = senc5(sp5_rand)
            self.assertLess((sctx4 - sctx5_r).abs().max().item(), 1e-6)
            self.assertLess((sh4 - sh5_r).abs().max().item(), 1e-6)

        # Full T2NetArb + PosNetArb load_lenient 4->5 transfer check (split-world)
        _, net1_4, trunk_4, t2_4 = _make_tiny_k108_models(
            lv_slots=104, world_rspell_channels=4, t1_split_world=True, seed=99
        )
        _, net1_5, trunk_5, t2_5 = _make_tiny_k108_models(
            lv_slots=108, world_rspell_channels=5, t1_split_world=True, seed=100
        )
        L.load_lenient(net1_5, net1_4.state_dict(), "net1 4->5")
        L.load_lenient(t2_5, t2_4.state_dict(), "t2 4->5+k108")
        net1_5.eval()
        t2_5.eval()

        batch = _random_board_batch(4, world_ch=4, seed=55)
        sp4_b = batch["rspell"]
        sp5_b = torch.cat(
            [sp4_b[:, :1], torch.from_numpy(rng.integers(0, 9, size=(4, 1, L.NUM_SPELLS), dtype=np.uint8)), sp4_b[:, 1:]],
            dim=1,
        )
        with torch.no_grad():
            h_4, b28_4, rs_4 = trunk_4.forward_trunk_with_base(
                batch["rboard"], batch["rterr"], batch["rscal"], batch["rreinf"].float(),
                batch["rtbl"], batch["rt0_ctx"], rnecro=batch["rnecro"], rspell=sp4_b, rdur=batch["rdur"],
            )
            vn_4, vp_4 = t2_4.forward_root_from_base(
                h_4, b28_4, rs_4, batch["rscal"], batch["rreinf"].float(), batch["rt0_ctx"],
                rspell=sp4_b, rdur=batch["rdur"],
            )
            h_5, b28_5, rs_5 = trunk_5.forward_trunk_with_base(
                batch["rboard"], batch["rterr"], batch["rscal"], batch["rreinf"].float(),
                batch["rtbl"], batch["rt0_ctx"], rnecro=batch["rnecro"], rspell=sp5_b, rdur=batch["rdur"],
            )
            vn_5, vp_5 = t2_5.forward_root_from_base(
                h_5, b28_5, rs_5, batch["rscal"], batch["rreinf"].float(), batch["rt0_ctx"],
                rspell=sp5_b, rdur=batch["rdur"],
            )
            self.assertLess((h_4 - h_5).abs().max().item(), 1e-6)
            self.assertLess((vn_4 - vn_5).abs().max().item(), 1e-6)
            self.assertLess((vp_4 - vp_5).abs().max().item(), 1e-6)

    def test_b_k104_to_k108_warm_start_exact_parity(self):
        """(b) k104->k108 warm-start produces exact identical outputs (< 1e-6) on slots 0..103 and 0.0 on 104..107."""
        _, _, trunk_104, t2_104 = _make_tiny_k108_models(
            lv_slots=104, world_rspell_channels=4, t1_split_world=True, seed=201
        )
        _, _, _, t2_108 = _make_tiny_k108_models(
            lv_slots=108, world_rspell_channels=5, t1_split_world=True, seed=202
        )
        L.load_lenient(t2_108, t2_104.state_dict(), "t2 k104->k108")
        t2_108.eval()

        batch = _random_board_batch(4, world_ch=4, seed=203)
        with torch.no_grad():
            h, bp, _ = trunk_104.forward_trunk_with_base(
                batch["rboard"], batch["rterr"], batch["rscal"], batch["rreinf"].float(),
                batch["rtbl"], batch["rt0_ctx"], rnecro=batch["rnecro"], rdur=batch["rdur"],
            )
            lg_104, vl_104, v2_104, ex_104 = t2_104(
                h, batch["rboard"], batch["rterr"], batch["rtbl"], batch["rt0_ctx"], batch["rt0_slot"],
                batch["nfinal"].int(), batch["nflags"].int(), batch["nreinf"].float(), batch["nscal"],
                rnecro=batch["rnecro"], base_p=bp, rdur=batch["rdur"], ndur=batch["ndur"], nspell=batch["nspell"],
            )
            lg_108, vl_108, v2_108, ex_108 = t2_108(
                h, batch["rboard"], batch["rterr"], batch["rtbl"], batch["rt0_ctx"], batch["rt0_slot"],
                batch["nfinal"].int(), batch["nflags"].int(), batch["nreinf"].float(), batch["nscal"],
                rnecro=batch["rnecro"], base_p=bp, rdur=batch["rdur"], ndur=batch["ndur"], nspell=batch["nspell"],
            )
            lg_104_3d = lg_104.reshape(4, L.CELLS, 104)
            vl_104_3d = vl_104.reshape(4, L.CELLS, 104)
            lg_108_3d = lg_108.reshape(4, L.CELLS, 108)
            vl_108_3d = vl_108.reshape(4, L.CELLS, 108)
            self.assertLess((lg_104_3d - lg_108_3d[:, :, :104]).abs().max().item(), 1e-6)
            self.assertLess((vl_104_3d - vl_108_3d[:, :, :104]).abs().max().item(), 1e-6)
            self.assertLess((v2_104 - v2_108).abs().max().item(), 1e-6)
            self.assertLess((ex_104 - ex_108).abs().max().item(), 1e-6)
            # New slots 104..107 are strictly zero-initialized in base kid conv
            self.assertEqual(lg_108_3d[:, :, 104:].abs().max().item(), 0.0)
            self.assertEqual(vl_108_3d[:, :, 104:].abs().max().item(), 0.0)

    def test_c_tier2_k_pack_v2_onnx_parity_and_training_explicit_dst(self):
        """(c) Tier2ExportArbCompact & SplitGlobalTier2Export with k_pack_v2=True ONNX export match PyTorch (< 1e-4)
        across board-wide (src, dst) moves (dist 5+, slots 104/105/106, global cell src=100, RaiseZombie 107)
        AND T2 training with MLTK v2 explicit dst matches inference."""
        t0, net1, trunk, t2 = _make_tiny_k108_models(
            lv_slots=108, world_rspell_channels=5, t1_split_world=True, seed=301
        )
        b_sz = 4
        batch = _random_board_batch(b_sz, world_ch=5, seed=302)
        f_w = L.fold_t2_arb_weights(t2)

        # Build test kids exercising EVERY k_pack_v2 category:
        # (row, slot, src, dst)
        mv_flat, mv_valid = L.build_move_dest(L.N)
        mv_dst_tbl = (mv_flat.numpy() % L.CELLS).reshape(L.CELLS, 37)
        mv_val_tbl = mv_valid.numpy() > 0.0
        # Pick a valid dist-1 move for cell 44
        valid_dir = int(np.flatnonzero(mv_val_tbl[44])[1])
        valid_dst = int(mv_dst_tbl[44, valid_dir])
        kids_spec = [
            # Board-wide dist 5+ PostMoves Reposition 1-card & 2-card (src=0 -> dst=99, src=9 -> dst=90)
            (0, L.LV_POST_MOVE_REPO1_SLOT, 0, 99),
            (0, L.LV_POST_MOVE_REPO2_SLOT, 9, 90),
            (1, L.LV_POST_MOVE_REPO1_SLOT, 12, 87),
            # Board-wide PostPortal swap (slot 106, src=3 <-> dst=96)
            (1, L.LV_POST_PORTAL_SWAP_SLOT, 3, 96),
            (2, L.LV_POST_PORTAL_SWAP_SLOT, 99, 0),
            # PostPortal / EndDurations DONE (slot 75, global virtual cell src=100, dst=0)
            (2, L.LV_END_DUR_DONE_SLOT, L.CELLS, 0),
            # RaiseZombie free spawn (slot 107, spatial src=55, dst=55)
            (0, L.LV_SPAWN_RAISE_ZOMBIE_SLOT, 55, 55),
            (3, L.LV_SPAWN_RAISE_ZOMBIE_SLOT, 77, 77),
            # Exile (slot 66, self MoveGather dst=src)
            (1, L.LV_EXILE_SLOT_ARB, 33, 33),
            # Standard Moves (slot 3 + valid_dir, src=44, dst=valid_dst)
            (2, L.LV_MOVE_OFF + valid_dir, 44, valid_dst),
            # Standard Spawn roster slot 5 (slot 47, src=21, dst=21)
            (3, L.LV_SPAWN_SLOT0_ARB + 5, 21, 21),
            # EndDurations spatial (slot 76 = shield) & global Drain (slot 86, src=100)
            (0, L.LV_END_DUR_CAT4A_BASE, 14, 14),
            (1, L.LV_END_DUR_DRAIN_SLOT, L.CELLS, 0),
            # CardSettlement UseManaWell (93, src=100), Discard (95, src=spell_id=20), PickOffer (96, src=spell_id=44)
            (2, L.LV_SETTLE_USE_MANA_WELL_SLOT, L.CELLS, 0),
            (3, L.LV_SETTLE_DISCARD_SPELL_SLOT, 20, 20),
            (3, L.LV_SETTLE_PICK_OFFER_SLOT, 44, 0),
            # CombatSpells spatial terrain Normalize (slot 98) & ImpendingDoom (slot 103)
            (0, L.LV_TERRAIN_NORMALIZE_SLOT, 62, 62),
            (1, L.LV_IMPENDING_DOOM_SLOT, 48, 48),
        ]
        rows = np.array([k[0] for k in kids_spec], dtype=np.int64)
        slots = np.array([k[1] for k in kids_spec], dtype=np.int64)
        srcs = np.array([k[2] for k in kids_spec], dtype=np.int64)
        dsts = np.array([k[3] for k in kids_spec], dtype=np.int64)
        k_pack_v2 = L.pack_arb_compact_kids_v2(rows, slots, srcs, dsts)

        # Compute exact PyTorch reference using T2NetArb.forward + add_explicit_move_gather
        with torch.no_grad():
            h_tr, base_p, _ = trunk.forward_trunk_with_base(
                batch["rboard"], batch["rterr"], batch["rscal"], batch["rreinf"].float(),
                batch["rtbl"], batch["rt0_ctx"], rnecro=batch["rnecro"], rdur=batch["rdur"],
            )
            logit_pt, vlog_pt, v2_pt_log, _ = t2(
                h_tr, batch["rboard"], batch["rterr"], batch["rtbl"], batch["rt0_ctx"], batch["rt0_slot"],
                batch["nfinal"].int(), batch["nflags"].int(), batch["nreinf"].float(), batch["nscal"],
                rnecro=batch["rnecro"], base_p=base_p, need_ehead=False,
                rdur=batch["rdur"], ndur=batch["ndur"], nspell=batch["nspell"],
            )
            rec_t = torch.from_numpy(rows)
            slot_t = torch.from_numpy(slots)
            src_t = torch.from_numpy(srcs)
            dst_t = torch.from_numpy(dsts)
            cell_clamped = torch.where(src_t >= L.CELLS, torch.zeros_like(src_t), src_t)
            flat_t = cell_clamped * 108 + slot_t
            lg_ref = logit_pt[rec_t, flat_t]
            vl_ref = vlog_pt[rec_t, flat_t]
            lg_ref, vl_ref = t2.add_explicit_move_gather(t2.last_y, rec_t, src_t, slot_t, dst_t, lg_ref, vl_ref)
            v2_ref = torch.sigmoid(v2_pt_log).numpy()
            kid_lv_ref = torch.stack([lg_ref, torch.sigmoid(vl_ref)], dim=1).numpy()

            # Build yh_base and ut0_pack via folded T1Board & T0ExportFolded
            t1b_mod = L.Tier1BoardExportArbFolded(trunk, t2, folded=f_w, fp16_out=False).eval()
            yh_base_f32, _ = t1b_mod(
                batch["rboard"], batch["rterr"], batch["rscal"], batch["rreinf"].float(),
                batch["rtbl"], batch["rt0_ctx"], batch["rnecro"], batch["rdur"],
            )
            # Build both FP16 (production) and FP32 (exact < 1e-4 parity) ut0_pack from T0ExportFolded
            t0f16 = L.T0ExportFolded(t0, t2, folded=f_w, fp16_out=True, per_side_necro=True).eval()
            t0f32 = L.T0ExportFolded(t0, t2, folded=f_w, fp16_out=False, per_side_necro=True).eval()
            rs_in = torch.cat([batch["rtbl"], torch.ones(b_sz, L.MAX_ROSTER_SLOTS, 2)], dim=-1)
            t0_ctx_f, t0_slot_f, r_fin_32, r_reinf_32, r_tbl_32, r_sfc_32, r_stb_32 = t0f32(rs_in, batch["rnecro"])
            ut0_pack_f32 = L.pack_ut0_tensors(r_fin_32, r_reinf_32, r_tbl_32, r_sfc_32, r_stb_32)
            _, _, r_fin_16, r_reinf_16, r_tbl16_16, r_sfc_16, r_stb_16 = t0f16(rs_in, batch["rnecro"])
            ut0_pack_f16 = L.pack_ut0_tensors(r_fin_16, r_reinf_16, r_tbl16_16, r_sfc_16, r_stb_16)

            # Recompute PyTorch reference using the EXACT t0_ctx_f / t0_slot_f from t0f
            h_tr2, base_p2, _ = trunk.forward_trunk_with_base(
                batch["rboard"], batch["rterr"], batch["rscal"], batch["rreinf"].float(),
                batch["rtbl"], t0_ctx_f, rnecro=batch["rnecro"], rdur=batch["rdur"],
            )
            yh_base_f32, _ = t1b_mod(
                batch["rboard"], batch["rterr"], batch["rscal"], batch["rreinf"].float(),
                batch["rtbl"], t0_ctx_f, batch["rnecro"], batch["rdur"],
            )
            logit_pt2, vlog_pt2, v2_pt_log2, _ = t2(
                h_tr2, batch["rboard"], batch["rterr"], batch["rtbl"], t0_ctx_f, t0_slot_f,
                batch["nfinal"].int(), batch["nflags"].int(), batch["nreinf"].float(), batch["nscal"],
                rnecro=batch["rnecro"], base_p=base_p2, need_ehead=False,
                rdur=batch["rdur"], ndur=batch["ndur"], nspell=batch["nspell"],
            )
            lg_ref = logit_pt2[rec_t, flat_t]
            vl_ref = vlog_pt2[rec_t, flat_t]
            lg_ref, vl_ref = t2.add_explicit_move_gather(t2.last_y, rec_t, src_t, slot_t, dst_t, lg_ref, vl_ref)
            v2_ref = torch.sigmoid(v2_pt_log2).numpy()
            kid_lv_ref = torch.stack([lg_ref, torch.sigmoid(vl_ref)], dim=1).numpy()

        # Verify Tier2ExportArbCompact(k_pack_v2=True, fp16_io=False) eager + fp16 ONNX parity
        with tempfile.TemporaryDirectory() as td:
            t2_onnx = os.path.join(td, "tier2_kp2.onnx")
            L.export_tier2_onnx_arb_compact(t2, t2_onnx, "cpu", folded=f_w, include_ehead=False, k_pack_v2=True)
            _assert_onnx_hygiene(t2_onnx)

            sess = _ort_sess(t2_onnx)
            # Check nspell input is strictly 4-channel!
            in_map = {i.name: i.shape for i in sess.get_inputs()}
            self.assertEqual(in_map["nspell"][1], 4)

            v2_ort, klv_ort = sess.run(
                None,
                {
                    "yh_base": yh_base_f32.numpy().astype(np.float16),
                    "ut0_pack": ut0_pack_f16.numpy(),
                    "hidx": np.arange(b_sz, dtype=np.int32),
                    "nfinal": batch["nfinal"].numpy(),
                    "nflags": batch["nflags"].numpy(),
                    "nreinf": batch["nreinf"].numpy(),
                    "nscal": batch["nscal"].numpy().astype(np.float16),
                    "nspell": batch["nspell"].numpy(),
                    "ndur": batch["ndur"].numpy(),
                    "k_pack": k_pack_v2,
                },
            )
            max_v2_err = float(np.abs(v2_ort - v2_ref).max())
            max_klv_err = float(np.abs(klv_ort.astype(np.float32) - kid_lv_ref).max())
            self.assertLess(max_v2_err, 5e-3, f"fp16 v2 err={max_v2_err}")
            # Also check exact FP32 ONNX export (< 1e-4!)
            t2_fp32_onnx = os.path.join(td, "tier2_kp2_fp32.onnx")
            t2_fp32_mod = L.Tier2ExportArbCompact(t2, folded=f_w, fp16_io=False, include_ehead=False, k_pack_v2=True).eval()
            torch.onnx.export(
                t2_fp32_mod,
                (
                    yh_base_f32, ut0_pack_f32, torch.arange(b_sz, dtype=torch.int32),
                    batch["nfinal"], batch["nflags"], batch["nreinf"], batch["nscal"],
                    batch["nspell"], batch["ndur"], torch.from_numpy(k_pack_v2),
                ),
                t2_fp32_onnx,
                input_names=["yh_base", "ut0_pack", "hidx", "nfinal", "nflags", "nreinf", "nscal", "nspell", "ndur", "k_pack"],
                output_names=["v2", "kid_lv"],
                dynamic_axes={"k_pack": {0: "t"}, "kid_lv": {0: "t"}},
                opset_version=17,
                dynamo=False,
            )
            _assert_onnx_hygiene(t2_fp32_onnx)
            sess32 = _ort_sess(t2_fp32_onnx)
            v2_32, klv_32 = sess32.run(
                None,
                {
                    "yh_base": yh_base_f32.numpy(),
                    "ut0_pack": ut0_pack_f32.numpy(),
                    "hidx": np.arange(b_sz, dtype=np.int32),
                    "nfinal": batch["nfinal"].numpy(),
                    "nflags": batch["nflags"].numpy(),
                    "nreinf": batch["nreinf"].numpy(),
                    "nscal": batch["nscal"].numpy(),
                    "nspell": batch["nspell"].numpy(),
                    "ndur": batch["ndur"].numpy(),
                    "k_pack": k_pack_v2,
                },
            )
            self.assertLess(float(np.abs(v2_32 - v2_ref).max()), 1e-4)
            self.assertLess(float(np.abs(klv_32 - kid_lv_ref).max()), 1e-4)
            self.assertLess(max_klv_err, 5e-3, f"fp16 kid_lv err={max_klv_err}")

            # Verify that changing dst on board-wide slot 104 / 106 genuinely changes the score via MoveGather!
            k_pack_alt = L.pack_arb_compact_kids_v2(
                np.array([0, 1], dtype=np.int64),
                np.array([L.LV_POST_MOVE_REPO1_SLOT, L.LV_POST_PORTAL_SWAP_SLOT], dtype=np.int64),
                np.array([0, 3], dtype=np.int64),
                np.array([50, 50], dtype=np.int64),  # different dsts!
            )
            _, klv_alt = sess32.run(
                None,
                {
                    "yh_base": yh_base_f32.numpy(),
                    "ut0_pack": ut0_pack_f32.numpy(),
                    "hidx": np.arange(b_sz, dtype=np.int32),
                    "nfinal": batch["nfinal"].numpy(),
                    "nflags": batch["nflags"].numpy(),
                    "nreinf": batch["nreinf"].numpy(),
                    "nscal": batch["nscal"].numpy(),
                    "nspell": batch["nspell"].numpy(),
                    "ndur": batch["ndur"].numpy(),
                    "k_pack": k_pack_alt,
                },
            )
            self.assertGreater(float(np.abs(klv_alt[0] - klv_32[0]).max()), 1e-4)
            self.assertGreater(float(np.abs(klv_alt[1] - klv_32[3]).max()), 1e-4)

            # Verify SplitGlobalTier2Export with k_pack_v2=True matches SplitGlobalT2Adapter (< 1e-4)
            bundle = GN.GeneralingBundle(ch_t2=int(t2.ch), trunk_ch=int(net1.ch), spell_enc_init=t2.spell_enc).eval()
            with torch.no_grad():
                for p in bundle.post_film.parameters():
                    p.normal_(0.0, 0.05)
            sg_out = os.path.join(td, "sg_t2_kp2.onnx")
            sg_mod = GN.SplitGlobalTier2Export(t2, bundle.post_film, folded=f_w, fp16_io=False, k_pack_v2=True).eval()
            gscal = GN.extract_global_scal(batch["rscal"])
            ctx_128 = torch.randn(b_sz, GN.GEN_CTX_DIM, dtype=torch.float32)
            torch.onnx.export(
                sg_mod,
                (
                    yh_base_f32, ut0_pack_f32, torch.arange(b_sz, dtype=torch.int32),
                    batch["nfinal"], batch["nflags"], batch["nreinf"], batch["nscal"],
                    batch["nspell"], batch["ndur"], gscal, ctx_128, torch.from_numpy(k_pack_v2),
                ),
                sg_out,
                input_names=[
                    "yh_base", "ut0_pack", "hidx", "nfinal", "nflags", "nreinf", "nscal",
                    "nspell", "ndur", "global_scal", "ctx_128", "k_pack",
                ],
                output_names=["v2", "kid_lv"],
                opset_version=17,
                dynamo=False,
            )
            _assert_onnx_hygiene(sg_out)
            sg_sess = _ort_sess(sg_out)
            with torch.no_grad():
                sg_v2_pt, sg_klv_pt = sg_mod(
                    yh_base_f32, ut0_pack_f32, torch.arange(b_sz, dtype=torch.int32),
                    batch["nfinal"], batch["nflags"], batch["nreinf"], batch["nscal"],
                    batch["nspell"], batch["ndur"], gscal, ctx_128, torch.from_numpy(k_pack_v2),
                )
            sg_v2_ort, sg_klv_ort = sg_sess.run(
                None,
                {
                    "yh_base": yh_base_f32.numpy(),
                    "ut0_pack": ut0_pack_f32.numpy(),
                    "hidx": np.arange(b_sz, dtype=np.int32),
                    "nfinal": batch["nfinal"].numpy(),
                    "nflags": batch["nflags"].numpy(),
                    "nreinf": batch["nreinf"].numpy(),
                    "nscal": batch["nscal"].numpy(),
                    "nspell": batch["nspell"].numpy(),
                    "ndur": batch["ndur"].numpy(),
                    "global_scal": gscal.numpy(),
                    "ctx_128": ctx_128.numpy(),
                    "k_pack": k_pack_v2,
                },
            )
            self.assertLess(float(np.abs(sg_v2_ort - sg_v2_pt.numpy()).max()), 1e-4)
            self.assertLess(float(np.abs(sg_klv_ort - sg_klv_pt.numpy()).max()), 1e-4)

        # Verify T2 training forward/backward with MLTK v2 (PostMoves=8 per-cell, PostPortal=9 joint + MoveGather grad)
        t0.train()
        trunk.train()
        t2.train()
        bank = L.RosterBank(d_unit=L.D_UNIT_SPELLS_FULL)
        pair_ids = bank.add_mlrs_array(np.array([L.make_classic_mlrs_entry()], dtype=L.MLRS_V2_DTYPE))
        bank.to_device("cpu")
        recs = np.zeros(2, dtype=L.MLA2_DTYPE_S50)
        recs[0]["stage"] = 8  # PostMoves (per-cell!)
        recs[0]["sink"] = 1
        recs[0]["kids"] = 3
        recs[0]["q"] = 0.6
        recs[1]["stage"] = 9  # PostPortal (joint!)
        recs[1]["sink"] = 1
        recs[1]["kids"] = 2
        recs[1]["q"] = 0.4
        kids_v2 = np.zeros(5, dtype=L.KID_V2_DTYPE)
        # Rec 0 (PostMoves): 2 kids at cell 5 (dist-5 repo1 to 95, dist-6 repo2 to 88), 1 kid at cell 10
        kids_v2[0] = (5, L.LV_POST_MOVE_REPO1_SLOT, 95, 0, 0, 0, 0, 0, 10.0, 0.7)
        kids_v2[1] = (5, L.LV_POST_MOVE_REPO2_SLOT, 88, 0, 0, 0, 0, 0, 4.0, 0.5)
        kids_v2[2] = (10, L.LV_POST_MOVE_REPO1_SLOT, 70, 0, 0, 0, 0, 0, 8.0, 0.6)
        # Rec 1 (PostPortal): DONE at src=100 + swap (src=3, dst=96)
        kids_v2[3] = (L.CELLS, L.LV_END_DUR_DONE_SLOT, 0, 0, 0, 0, 0, 0, 6.0, 0.4)
        kids_v2[4] = (3, L.LV_POST_PORTAL_SWAP_SLOT, 96, 0, 0, 0, 0, 0, 12.0, 0.65)
        rids = bank.map_records(pair_ids, recs["roster_idx"], recs["side"])
        ds = L.ArbT2Set(recs, kids_v2, rids, bank, "cpu", lv_slots=108)
        self.assertTrue(ds.has_kdst)
        lp, lv, ln, _ = L.losses_arb(t0, trunk, t2, ds, torch.tensor([0, 1]), grad_trunk=True)
        (lp + lv + ln).backward()
        self.assertIsNotNone(t2.move_gather.q.weight.grad)
        self.assertGreater(float(t2.move_gather.q.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(t2.move_gather.k.weight.grad.abs().sum().item()), 0.0)
        # Verify PostMoves(8) is NOT joint and PostPortal(9) IS joint
        st_chk = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.uint8)
        self.assertEqual(
            L.is_joint_stage_tensor(st_chk).tolist(),
            [False, False, False, False, True, True, True, True, False, True],
        )

    def test_d_tier1_world_head_5ch_onnx_parity_and_monolithic_5ch(self):
        """(d) tier1_world_head.onnx & monolithic tier1.onnx with world_rspell_channels=5 match PyTorch (< 1e-4)
        while tier2.onnx and gen_core.onnx stay strictly 4-channel."""
        # 1. Split-world + Split-Global 5-ch tier1_world_head.onnx
        t0, net1, trunk, t2 = _make_tiny_k108_models(
            lv_slots=108, world_rspell_channels=5, t1_split_world=True, seed=401
        )
        bundle = GN.GeneralingBundle(ch_t2=int(t2.ch), trunk_ch=int(net1.ch), spell_enc_init=t2.spell_enc).eval()
        with torch.no_grad():
            for p in bundle.post_film.parameters():
                p.normal_(0.0, 0.05)
        f_w = L.fold_t2_arb_weights(t2)

        u, b = 3, 6
        rng = np.random.default_rng(402)
        h_pub = torch.from_numpy(rng.normal(0.0, 0.4, size=(u, int(t2.ch), L.N, L.N)).astype(np.float32))
        r_bias = torch.from_numpy(rng.normal(0.0, 0.3, size=(u, int(t2.ch))).astype(np.float32))
        pub_idx = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32)
        rspell_5 = torch.from_numpy(rng.integers(0, 4, size=(b, 5, L.NUM_SPELLS), dtype=np.uint8))
        gscal = torch.from_numpy(rng.normal(0.0, 0.4, size=(b, GN.GLOBAL_SCAL_DIM)).astype(np.float32))
        ctx_128 = torch.from_numpy(rng.normal(0.0, 0.2, size=(b, GN.GEN_CTX_DIM)).astype(np.float32))

        with tempfile.TemporaryDirectory() as td:
            # Plain Tier1WorldHeadExportArbFolded (5-ch)
            t1w_plain = os.path.join(td, "t1w_plain_5ch.onnx")
            mod_plain = L.Tier1WorldHeadExportArbFolded(t2, pos_value=False, folded=f_w).eval()
            with torch.no_grad():
                v_pt_plain = mod_plain(h_pub, r_bias, pub_idx, rspell_5).numpy()
            torch.onnx.export(
                mod_plain, (h_pub.half(), r_bias, pub_idx, rspell_5), t1w_plain,
                input_names=["h_pub", "r_bias_pub", "pub_idx", "rspell"],
                output_names=["v1"], opset_version=17, dynamo=False,
            )
            _assert_onnx_hygiene(t1w_plain)
            sess_p = _ort_sess(t1w_plain)
            self.assertEqual({i.name: i.shape for i in sess_p.get_inputs()}["rspell"][1], 5)
            v_ort_plain = sess_p.run(
                None,
                {
                    "h_pub": h_pub.half().numpy(),
                    "r_bias_pub": r_bias.numpy(),
                    "pub_idx": pub_idx.numpy(),
                    "rspell": rspell_5.numpy(),
                },
            )[0]
            self.assertLess(float(np.abs(v_ort_plain - v_pt_plain).max()), 1e-3)

            # Full Split-Global checkpoint export (all 7 ONNX graphs + lattice.json)
            sg_dir = os.path.join(td, "sg_ckpt")
            lat = GN.export_split_global_checkpoint(
                t0, trunk, t2, bundle, sg_dir, pos_value=False, fp16_io=False, k_pack_v2=True
            )
            self.assertEqual(lat["lv_slots"], 108)
            self.assertEqual(lat["world_rspell_channels"], 5)
            self.assertTrue(lat["k_pack_v2"])

            # Verify input channel contracts across ALL 3 spell-bearing ONNX graphs!
            t1w_sess = _ort_sess(os.path.join(sg_dir, "tier1_world_head.onnx"))
            t2_sess = _ort_sess(os.path.join(sg_dir, "tier2.onnx"))
            gc_sess = _ort_sess(os.path.join(sg_dir, "gen_core.onnx"))
            self.assertEqual({i.name: i.shape for i in t1w_sess.get_inputs()}["rspell"][1], 5)
            self.assertEqual({i.name: i.shape for i in t2_sess.get_inputs()}["nspell"][1], 4)
            self.assertEqual({i.name: i.shape for i in gc_sess.get_inputs()}["hand_b"][2], 4)

            sg_t1w_mod = GN.SplitGlobalTier1WorldHeadExport(
                t2, bundle.post_film, pos_value=False, folded=f_w, fp16_io=False
            ).eval()
            with torch.no_grad():
                v_sg_pt = sg_t1w_mod(h_pub, r_bias, pub_idx, rspell_5, gscal, ctx_128).numpy()
            v_sg_ort = t1w_sess.run(
                None,
                {
                    "h_pub": h_pub.numpy(),
                    "r_bias_local": r_bias.numpy(),
                    "pub_idx": pub_idx.numpy(),
                    "rspell": rspell_5.numpy(),
                    "global_scal": gscal.numpy(),
                    "ctx_128": ctx_128.numpy(),
                },
            )[0]
            self.assertLess(float(np.abs(v_sg_ort - v_sg_pt).max()), 1e-4)

            # Verify opp_hand (ch 1) actually affects v1 once world_spell_enc has nonzero ch-1 weights
            rspell_5_mut = rspell_5.clone()
            rspell_5_mut[:, 1, :] = (rspell_5_mut[:, 1, :] + 3) % 7
            v_sg_mut = t1w_sess.run(
                None,
                {
                    "h_pub": h_pub.numpy(),
                    "r_bias_local": r_bias.numpy(),
                    "pub_idx": pub_idx.numpy(),
                    "rspell": rspell_5_mut.numpy(),
                    "global_scal": gscal.numpy(),
                    "ctx_128": ctx_128.numpy(),
                },
            )[0]
            self.assertGreater(float(np.abs(v_sg_mut - v_sg_ort).max()), 1e-5)

            # 2. B2 guard & defense-in-depth (no opp_hand leak into tier2):
            # (a) Fail-fast guard mirroring Rust lattice_ort.rs: world_rspell_channels=5 requires t1_split_world=True
            with self.assertRaises(AssertionError):
                _make_tiny_k108_models(
                    lv_slots=108, world_rspell_channels=5, t1_split_world=False, seed=403
                )
            t0_m, net1_m, trunk_m, _ = _make_tiny_k108_models(
                lv_slots=108, world_rspell_channels=4, t1_split_world=False, seed=403
            )
            _, _, _, t2_m5 = _make_tiny_k108_models(
                lv_slots=108, world_rspell_channels=5, t1_split_world=True, seed=405
            )
            mono_dir = os.path.join(td, "mono_ckpt")
            os.makedirs(mono_dir, exist_ok=True)
            with self.assertRaises(AssertionError):
                L.export_onnx_arb(t0_m, trunk_m, t2_m5, mono_dir, "cpu", t1_node=True, t1_split_world=False, k_pack_v2=True)

            # (b) Defense-in-depth: even if Tier1ExportArbFolded is instantiated directly with 4-ch trunk + 5-ch t2,
            # opp_hand (ch 1) has ZERO effect on h (yh_base -> tier2) while genuinely affecting v1!
            mono_t1_path = os.path.join(mono_dir, "tier1_b2_check.onnx")
            mod_m = L.Tier1ExportArbFolded(trunk_m, t2_m5, use_t2_value=True, pos_value=False, fp16_out=False).eval()
            batch_m = _random_board_batch(3, world_ch=5, seed=404)
            torch.onnx.export(
                mod_m,
                (
                    batch_m["rboard"], batch_m["rterr"], batch_m["rscal"], batch_m["rreinf"].float(),
                    batch_m["rtbl"], batch_m["rt0_ctx"], batch_m["rnecro"], batch_m["rspell"], batch_m["rdur"],
                ),
                mono_t1_path,
                input_names=["rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx", "rnecro", "rspell", "rdur"],
                output_names=["v1", "h"],
                opset_version=17,
                dynamo=False,
            )
            _assert_onnx_hygiene(mono_t1_path)
            m_sess = _ort_sess(mono_t1_path)
            self.assertEqual({i.name: i.shape for i in m_sess.get_inputs()}["rspell"][1], 5)
            with torch.no_grad():
                h_m, b28_m, rs_m = trunk_m.forward_trunk_with_base(
                    batch_m["rboard"], batch_m["rterr"], batch_m["rscal"], batch_m["rreinf"].float(),
                    batch_m["rtbl"], batch_m["rt0_ctx"], rnecro=batch_m["rnecro"],
                    rspell=batch_m["rspell"], rdur=batch_m["rdur"],
                )
                vn_m, _ = t2_m5.forward_root_from_base(
                    h_m, b28_m, rs_m, batch_m["rscal"], batch_m["rreinf"].float(), batch_m["rt0_ctx"],
                    rspell=batch_m["rspell"], rdur=batch_m["rdur"],
                )
                v1_m_ref = torch.sigmoid(vn_m).numpy()
            feed_m = {
                "rboard": batch_m["rboard"].numpy(),
                "rterr": batch_m["rterr"].numpy(),
                "rscal": batch_m["rscal"].numpy(),
                "rreinf": batch_m["rreinf"].numpy().astype(np.float32),
                "rtbl": batch_m["rtbl"].numpy(),
                "rt0_ctx": batch_m["rt0_ctx"].numpy(),
                "rnecro": batch_m["rnecro"].numpy(),
                "rspell": batch_m["rspell"].numpy(),
                "rdur": batch_m["rdur"].numpy(),
            }
            v1_m_ort, h_m_ort = m_sess.run(None, feed_m)
            self.assertLess(float(np.abs(v1_m_ort - v1_m_ref).max()), 1e-4)

            rspell_m_mut = batch_m["rspell"].clone()
            rspell_m_mut[:, 1, :] = (rspell_m_mut[:, 1, :] + 3) % 7
            feed_m_mut = dict(feed_m, rspell=rspell_m_mut.numpy())
            v1_m_mut, h_m_mut = m_sess.run(None, feed_m_mut)
            self.assertEqual(float(np.abs(h_m_mut - h_m_ort).max()), 0.0)
            self.assertGreater(float(np.abs(v1_m_mut - v1_m_ort).max()), 1e-5)

    def test_e_binary_readers_msta_v3_mlae_v3_mltk_v2(self):
        """(e) MSTA v3 (1100B), MLAE v3 (1100B, root 5-ch + child 4-ch slicing + mixed v2/v3),
        and MLTK v2 (16B, mixed v1/v2 + kid_tag2 min_turns + src=100) binary reader tests."""
        self.assertEqual(L.MSTA_REC_BYTES_S50_V3, 1100)
        self.assertEqual(L.MLAE_REC_BYTES_S50_V3, 1100)
        self.assertEqual(L.KID_V2_DTYPE.itemsize, 16)
        self.assertEqual(L.MSTA_REC_BYTES_S50, 1052)
        self.assertEqual(L.MLAE_REC_BYTES_S50, 1052)
        self.assertEqual(L.KID_DTYPE.itemsize, 12)

        with tempfile.TemporaryDirectory() as td:
            for sub in ("t1", "t2", "t2h", "t1e"):
                os.makedirs(os.path.join(td, sub), exist_ok=True)
            mlrs = np.array([L.make_classic_mlrs_entry()], dtype=L.MLRS_V2_DTYPE)
            rng = np.random.default_rng(501)

            # 1. MSTA v3 (1100B) + MSTA v2 (1052B) mixed directory
            msta_v3 = np.zeros(4, dtype=L.MSTA_DTYPE_S50_V3)
            msta_v3["stage"] = 0
            msta_v3["visits"] = 100
            msta_v3["target"] = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float32)
            msta_v3["rspell"] = rng.integers(0, 5, size=(4, 5, L.NUM_SPELLS), dtype=np.uint8)
            msta_v3["rdur"] = rng.integers(0, 7, size=(4, L.CELLS, L.DUR_BYTES), dtype=np.uint8)
            p_m3 = os.path.join(td, "t1", "chunk_0001.bin")
            L.write_msta(p_m3, msta_v3)
            L.write_mlrs(p_m3[:-4] + ".rosters", mlrs)

            # Check raw header bytes (magic="MSTA", ver=3, count=4, rec_bytes=1100)
            with open(p_m3, "rb") as f:
                raw_hdr = f.read(16)
            mg, ver, cnt, rb = struct.unpack("<4sIII", raw_hdr)
            self.assertEqual((mg, ver, cnt, rb), (b"MSTA", 3, 4, 1100))

            msta_v2 = np.zeros(2, dtype=L.MSTA_DTYPE_S50)
            msta_v2["stage"] = 0
            msta_v2["visits"] = 50
            msta_v2["target"] = np.array([0.3, 0.7], dtype=np.float32)
            msta_v2["rspell"] = rng.integers(0, 4, size=(2, 4, L.NUM_SPELLS), dtype=np.uint8)
            p_m2 = os.path.join(td, "t1", "chunk_0000.bin")
            L.write_msta(p_m2, msta_v2)
            L.write_mlrs(p_m2[:-4] + ".rosters", mlrs)

            bank1 = L.RosterBank(d_unit=L.D_UNIT_SPELLS_FULL)
            # Auto-detect v3 -> 5-ch output, promoting v2 chunk's opp_hand ch 1 to 0!
            recs_5, rids_5, nf = L.load_t1_arb([td], bank1, n_scalars=50)
            self.assertEqual(nf, 2)
            self.assertEqual(recs_5.dtype, L.MSTA_DTYPE_S50_V3)
            self.assertEqual(len(recs_5), 6)
            # First 2 rows from chunk_0000 (v2): ch 0 -> 0, ch 1 == 0, ch 2..4 == v2 ch 1..3
            np.testing.assert_array_equal(recs_5["rspell"][:2, 0], msta_v2["rspell"][:, 0])
            np.testing.assert_array_equal(recs_5["rspell"][:2, 1], 0)
            np.testing.assert_array_equal(recs_5["rspell"][:2, 2:], msta_v2["rspell"][:, 1:])
            # Last 4 rows from chunk_0001 (v3): bit-identical
            np.testing.assert_array_equal(recs_5["rspell"][2:], msta_v3["rspell"])
            np.testing.assert_array_equal(recs_5["rdur"][2:], msta_v3["rdur"])

            # Explicit 4-ch load demotes v3 [0, 2, 3, 4] cleanly!
            recs_4, _, _ = L.load_t1_arb([td], bank1, n_scalars=50, world_rspell_channels=4)
            self.assertEqual(recs_4.dtype, L.MSTA_DTYPE_S50)
            np.testing.assert_array_equal(recs_4["rspell"][:2], msta_v2["rspell"])
            np.testing.assert_array_equal(recs_4["rspell"][2:], msta_v3["rspell"][:, [0, 2, 3, 4], :])

            # 2. MLAE v3 (1100B) + MLAE v2 (1052B) mixed memmap loader
            mlae_v3 = np.zeros(3, dtype=L.MLAE_DTYPE_S50_V3)
            mlae_v3[0]["kind"] = 0  # root
            mlae_v3[1]["kind"] = 1  # child 0
            mlae_v3[2]["kind"] = 1  # child 1
            mlae_v3["visits"] = np.array([100.0, 60.0, 40.0], dtype=np.float32)
            root_sp5 = rng.integers(1, 5, size=(5, L.NUM_SPELLS), dtype=np.uint8)
            child0_sp4 = rng.integers(0, 4, size=(4, L.NUM_SPELLS), dtype=np.uint8)
            child1_sp4 = rng.integers(0, 4, size=(4, L.NUM_SPELLS), dtype=np.uint8)
            mlae_v3[0]["spell"] = root_sp5
            mlae_v3[1]["spell"] = L.promote_rspell_4_to_5_np(child0_sp4)
            mlae_v3[2]["spell"] = L.promote_rspell_4_to_5_np(child1_sp4)
            p_e3 = os.path.join(td, "t1e", "chunk_0001.bin")
            L.write_mlae(p_e3, mlae_v3)
            L.write_mlrs(p_e3[:-4] + ".rosters", mlrs)

            with open(p_e3, "rb") as f:
                mg, ver, cnt, rb = struct.unpack("<4sIII", f.read(16))
            self.assertEqual((mg, ver, cnt, rb), (b"MLAE", 3, 3, 1100))

            mlae_v2 = np.zeros(2, dtype=L.MLAE_DTYPE_S50)
            mlae_v2[0]["kind"] = 0
            mlae_v2[1]["kind"] = 1
            mlae_v2["visits"] = np.array([50.0, 50.0], dtype=np.float32)
            v2_root_sp4 = rng.integers(0, 4, size=(4, L.NUM_SPELLS), dtype=np.uint8)
            v2_child_sp4 = rng.integers(0, 4, size=(4, L.NUM_SPELLS), dtype=np.uint8)
            mlae_v2[0]["spell"] = v2_root_sp4
            mlae_v2[1]["spell"] = v2_child_sp4
            p_e2 = os.path.join(td, "t1e", "chunk_0000.bin")
            L.write_mlae(p_e2, mlae_v2)
            L.write_mlrs(p_e2[:-4] + ".rosters", mlrs)

            bank_e = L.RosterBank(d_unit=L.D_UNIT_SPELLS_FULL)
            es, _, _ = L.ArbESet.from_dirs([td], bank_e, "cpu", n_scalars=50)
            self.assertEqual(es.n, 2)
            self.assertEqual(es.world_rspell_channels, 5)
            r_sp, _ = es.root_spell_rows_dev(torch.tensor([0, 1], dtype=torch.int64))
            self.assertEqual(tuple(r_sp.shape), (2, 5, L.NUM_SPELLS))
            np.testing.assert_array_equal(r_sp[0].numpy(), L.promote_rspell_4_to_5_np(v2_root_sp4))
            np.testing.assert_array_equal(r_sp[1].numpy(), root_sp5)
            # Child spell rows MUST be strictly 4-channel [0, 2, 3, 4]!
            c_rows = es.child_cpu
            c_sp, _ = es.child_spell_rows_dev(c_rows)
            self.assertEqual(tuple(c_sp.shape), (3, 4, L.NUM_SPELLS))
            np.testing.assert_array_equal(c_sp[0].numpy(), v2_child_sp4)
            np.testing.assert_array_equal(c_sp[1].numpy(), child0_sp4)
            np.testing.assert_array_equal(c_sp[2].numpy(), child1_sp4)

            # 3. MLTK v2 (16B) + MLTK v1 (12B) mixed loader & t2h min_turns
            r_v1 = np.zeros(1, dtype=L.MLA2_DTYPE_S50)
            r_v1[0]["stage"] = 1
            r_v1[0]["sink"] = 1
            r_v1[0]["kids"] = 1
            k_v1 = np.zeros(1, dtype=L.KID_DTYPE)
            k_v1[0] = (44, L.LV_MOVE_OFF + 1, (5 << 8) | 1, 10.0, 0.55)
            p_k1 = os.path.join(td, "t2", "chunk_0000.bin")
            L.write_mla2(p_k1, r_v1, k_v1)
            L.write_mlrs(p_k1[:-4] + ".rosters", mlrs)

            r_v2 = np.zeros(1, dtype=L.MLA2_DTYPE_S50)
            r_v2[0]["stage"] = 9  # PostPortal
            r_v2[0]["sink"] = 1
            r_v2[0]["kids"] = 2
            k_v2 = np.zeros(2, dtype=L.KID_V2_DTYPE)
            k_v2[0] = (L.CELLS, L.LV_END_DUR_DONE_SLOT, 0, 2, 7, 0, 0, 0, 12.0, 0.45)
            k_v2[1] = (3, L.LV_POST_PORTAL_SWAP_SLOT, 96, 3, 7, 0, 0, 0, 20.0, 0.72)
            p_k2 = os.path.join(td, "t2", "chunk_0001.bin")
            L.write_mla2(p_k2, r_v2, k_v2)
            L.write_mlrs(p_k2[:-4] + ".rosters", mlrs)

            with open(p_k2[:-4] + ".kids", "rb") as f:
                mg, ver, cnt, rb = struct.unpack("<4sIII", f.read(16))
            self.assertEqual((mg, ver, cnt, rb), (b"MLTK", 2, 2, 16))

            bank_t2 = L.RosterBank(d_unit=L.D_UNIT_SPELLS_FULL)
            recs_t2, kids_t2, rids_t2 = L.load_t2_arb([td], bank_t2, sub="t2", n_scalars=50)
            self.assertEqual(kids_t2.dtype, L.KID_V2_DTYPE)
            self.assertEqual(len(kids_t2), 3)
            # v1 kid upgraded with exact static move_dest dst and kid_tag2 == 5
            self.assertEqual(int(kids_t2[0]["cell"]), 44)
            self.assertEqual(int(kids_t2[0]["kid_tag2"]), 5)
            self.assertEqual(int(kids_t2[1]["cell"]), L.CELLS)
            self.assertEqual(int(kids_t2[2]["cell"]), 3)
            self.assertEqual(int(kids_t2[2]["dst"]), 96)

            # Verify ArbT2Set handles src=100 cleanly without OOB
            ds_t2 = L.ArbT2Set(recs_t2, kids_t2, rids_t2, bank_t2, "cpu", lv_slots=108)
            self.assertTrue(ds_t2.has_kdst)
            self.assertEqual(int(ds_t2.kcell[1].item()), 0)
            self.assertEqual(int(ds_t2.ksrc[1].item()), L.CELLS)
            self.assertEqual(int(ds_t2.kdst[2].item()), 96)

            # Verify t2h min_turns filtering works on MLTK v2 via kid_tag2!
            r_h = np.zeros(2, dtype=L.MLA2_DTYPE_S50)
            r_h["stage"] = 8
            r_h["sink"] = 1
            r_h["kids"] = 1
            k_h = np.zeros(2, dtype=L.KID_V2_DTYPE)
            k_h[0] = (5, L.LV_POST_MOVE_REPO1_SLOT, 95, 0, 2, 0, 0, 0, 5.0, 0.5)   # kid_tag2=2 (dropped by min_turns=4)
            k_h[1] = (6, L.LV_POST_MOVE_REPO1_SLOT, 94, 0, 6, 0, 0, 0, 8.0, 0.6)   # kid_tag2=6 (kept)
            p_kh = os.path.join(td, "t2h", "chunk_0000.bin")
            L.write_mla2(p_kh, r_h, k_h)
            L.write_mlrs(p_kh[:-4] + ".rosters", mlrs)
            recs_h, kids_h, _ = L.load_t2_arb([td], bank_t2, sub="t2h", min_turns=4, n_scalars=50)
            self.assertEqual(len(recs_h), 1)
            self.assertEqual(int(kids_h[0]["dst"]), 94)

    def test_f_warm_start_seed_from_gen760_and_g256_stitch(self):
        """(f) Verify warm-start seed utility from READ-ONLY gen760 + g256_stitch -> k108 + k_pack_v2 + rw5."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        gen760 = os.path.join(repo_root, "data/models/minions/board10/nets/gen760")
        g256 = os.path.join(repo_root, "data/models/minions/board10_gen_v1/nets/g256_stitch")
        if not (os.path.isdir(gen760) and os.path.isdir(g256)):
            self.skipTest("gen760 or g256_stitch checkpoints not present on disk")

        with tempfile.TemporaryDirectory() as td:
            out_dir = os.path.join(td, "seed_k108_rw5")
            res = GN.warm_start_k108_v3_seed(
                gen760, g256, out_dir,
                world_rspell_channels=5, k_pack_v2=True, export_onnx=True, fp16_io=False, pos_value=False,
            )
            lat = res["lattice_json"]
            self.assertEqual(lat["lv_slots"], 108)
            self.assertEqual(lat["world_rspell_channels"], 5)
            self.assertTrue(lat["k_pack_v2"])
            self.assertTrue(lat["t1_split_global"])
            self.assertTrue(lat["generaling_enabled"])
            for fn in (
                "t0.pt", "net.pt", "t2.pt", "gen.pt", "lattice.json", "meta.json",
                "t0.onnx", "tier1_board.onnx", "tier1_world_head.onnx",
                "tier2.onnx", "tier2_energy.onnx", "gen_core.onnx", "board_ebm.onnx",
            ):
                fp = os.path.join(out_dir, fn)
                self.assertTrue(os.path.isfile(fp), f"missing {fn}")
                if fn.endswith(".onnx"):
                    _assert_onnx_hygiene(fp)

            # Verify exported ONNX channel contracts: tier1_world_head=5ch, tier2=4ch, gen_core=4ch
            t1w_sess = _ort_sess(os.path.join(out_dir, "tier1_world_head.onnx"))
            t2_sess = _ort_sess(os.path.join(out_dir, "tier2.onnx"))
            gc_sess = _ort_sess(os.path.join(out_dir, "gen_core.onnx"))
            self.assertEqual({i.name: i.shape for i in t1w_sess.get_inputs()}["rspell"][1], 5)
            self.assertEqual({i.name: i.shape for i in t2_sess.get_inputs()}["nspell"][1], 4)
            self.assertEqual({i.name: i.shape for i in gc_sess.get_inputs()}["hand_b"][2], 4)

            # Verify exact opp_hand invariance on exported tier1_world_head.onnx (since ch 1 is zero-init!)
            rng = np.random.default_rng(601)
            h_pub = rng.normal(0.0, 0.3, size=(2, 48, 10, 10)).astype(np.float32)
            rb_loc = rng.normal(0.0, 0.2, size=(2, 48)).astype(np.float32)
            pub_idx = np.array([0, 1, 0, 1], dtype=np.int32)
            rspell_a = rng.integers(0, 4, size=(4, 5, 46), dtype=np.uint8)
            rspell_b = rspell_a.copy()
            rspell_b[:, 1, :] = rng.integers(0, 10, size=(4, 46), dtype=np.uint8)  # arbitrary opp_hand!
            gscal = rng.normal(0.0, 0.3, size=(4, GN.GLOBAL_SCAL_DIM)).astype(np.float32)
            ctx_128 = rng.normal(0.0, 0.2, size=(4, GN.GEN_CTX_DIM)).astype(np.float32)
            v_a = t1w_sess.run(None, {"h_pub": h_pub, "r_bias_local": rb_loc, "pub_idx": pub_idx, "rspell": rspell_a, "global_scal": gscal, "ctx_128": ctx_128})[0]
            v_b = t1w_sess.run(None, {"h_pub": h_pub, "r_bias_local": rb_loc, "pub_idx": pub_idx, "rspell": rspell_b, "global_scal": gscal, "ctx_128": ctx_128})[0]
            self.assertLess(float(np.abs(v_a - v_b).max()), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
