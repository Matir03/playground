#!/usr/bin/env python3
"""Unit tests for Spell Era Wave 1 (`s50/k98/d16`, v2 MSTA/MLA2/MLAE, SpellEncoder, SpellGather,
W1 joint single-variable softmax on stages 4 & 5, W2 spatial parity + tier2_energy.onnx + TRT UINT8 rule,
Offer A/B permutation symmetry, and lossless s36/k73/d15 -> s50/k98/d16 surgery)."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MINIONS_N", "10")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

import minions_lattice_learner as L
import minions_steps_learner as SL
import reexport_arb24_fast as REX
import upgrade_to_spells as US


def _make_random_s50_models(c1=32, b1=1, c2=24, b2=1, seed=42, init_spell_receivers=False):
    """Build a small `s50/k98/d16` `(t0, net1, trunk, t2)` triplet on CPU.
    When `init_spell_receivers=True`, randomizes all zero-init spell/dur projections so
    every spell path (SpellEncoder, SpellGather, rdur, ndur, global-slot kid) is strictly active."""
    torch.manual_seed(seed)
    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
        t0 = L.RosterT0Net(d_unit=L.D_UNIT_SPELLS)
        net1 = L.PosNetArb(
            c1, b1, d_unit=L.D_UNIT_SPELLS, n_global_scalars=L.N_GLOBAL_SCALARS_S50, per_side_necro=True
        )
        trunk = L.TrunkArb(net1)
        t2 = L.T2NetArb(
            c1, c2, b2, lview=True, energy_arch="conv3x3_pool", vhead_res=True, kid_move_gather=True,
            d_unit=L.D_UNIT_SPELLS, n_global_scalars=L.N_GLOBAL_SCALARS_S50, per_side_necro=True,
            lv_slots=L.LV_SLOTS_SPELLS_K98,
        )
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    if init_spell_receivers:
        with torch.no_grad():
            for p in (
                net1.spell_film.weight, net1.spell_film.bias, net1.rdur_proj.weight,
                t2.rdur_to_inp.weight, t2.ndur_to_inp.weight, t2.spell_to_inp.weight,
                t2.spell_gather.q_dur.weight, t2.spell_gather.q_disc.weight,
                t2.spell_gather.q_pick.weight, t2.spell_gather.q_alt.weight,
                t2.spell_gather.b_proj.weight,
                t2.kid.weight, t2.kid.bias,
                t2.move_gather.q.weight, t2.move_gather.k.weight,
                t2.spawn_gather.stat_q.weight, t2.spawn_gather.stat_b.weight,
                t2.spawn_gather.q_proj.weight, t2.spawn_gather.b_proj.weight,
            ):
                p.normal_(0.0, 0.15)
    return t0, net1, trunk, t2


def _make_synth_v2_dir(root_dir, seed=77, n_t1=16, n_t2=24, n_e_groups=6):
    """Write a complete synthetic v2 (`s50/k98`) dataset dir (`t1/`, `t2/`, `t1e/`) with stages 0..5."""
    rng = np.random.default_rng(seed)
    rosters = np.empty(2, dtype=L.MLRS_V2_DTYPE)
    rosters[0] = L.make_classic_mlrs_entry(necro_p0="mana", necro_p1="arcane")
    rosters[1] = L.make_classic_mlrs_entry(slot_perm=(3, 2, 1, 0), necro_p0="basic", necro_p1="mana")
    # Give Ghost (slot 3 in roster 0) FLAG2_WARD
    rosters[0]["slots"][3]["flags2"] |= L.FLAG2_WARD

    # 1. MSTA v2 (t1/)
    t1_recs = np.zeros(n_t1, dtype=L.MSTA_DTYPE_S50)
    for i in range(n_t1):
        t1_recs[i]["roster_idx"] = i % 2
        t1_recs[i]["side"] = i % 2
        t1_recs[i]["stage"] = 0 if (i % 4 != 3) else 3
        t1_recs[i]["visits"] = 100
        t1_recs[i]["turn"] = i % 10
        t1_recs[i]["outcome"] = 3 if (i % 2 == 0) else 1
        t1_recs[i]["target"] = float(rng.uniform(0.1, 0.9))
        t1_recs[i]["prior"] = 0.5
        t1_recs[i]["rscal"] = rng.uniform(0.0, 0.5, size=L.N_GLOBAL_SCALARS_S50).astype(np.float32)
        t1_recs[i]["rscal"][9:12] = 0.0
        t1_recs[i]["rscal"][46:48] = 0.0
        t1_recs[i]["rboard"][0] = 1
        t1_recs[i]["rboard"][SL.CELLS - 1] = 27
        t1_recs[i]["rspell"][0, 27] = 2
        t1_recs[i]["rspell"][3, 27] = 1
        t1_recs[i]["rspell"][3, 30] = 1
        t1_recs[i]["rdur"][5] = [1, 3, 0, (1 << 5) | (1 << 6)]
    L.write_msta(os.path.join(root_dir, "t1", "chunk_0000.bin"), t1_recs)
    L.write_mlrs(os.path.join(root_dir, "t1", "chunk_0000.rosters"), rosters)

    # 2. MLA2 v2 + MLTK (t2/) covering all 6 stages (0..5)
    t2_recs = np.zeros(n_t2, dtype=L.MLA2_DTYPE_S50)
    kids_list = []
    for i in range(n_t2):
        st = i % 6
        t2_recs[i]["roster_idx"] = i % 2
        t2_recs[i]["side"] = i % 2
        t2_recs[i]["stage"] = st
        t2_recs[i]["sink"] = 1
        t2_recs[i]["turn"] = i % 10
        t2_recs[i]["n"] = 20.0
        t2_recs[i]["q"] = float(rng.uniform(0.2, 0.8))
        t2_recs[i]["rscal"] = rng.uniform(0.0, 0.5, size=L.N_GLOBAL_SCALARS_S50).astype(np.float32)
        t2_recs[i]["nscal"] = t2_recs[i]["rscal"].copy()
        t2_recs[i]["rboard"][0] = 1
        t2_recs[i]["rboard"][SL.CELLS - 1] = 27
        t2_recs[i]["rspell"][0, 27] = 1
        t2_recs[i]["rspell"][0, 30] = 1
        t2_recs[i]["rspell"][3, 27] = 1
        t2_recs[i]["rspell"][3, 30] = 1
        t2_recs[i]["nspell"] = t2_recs[i]["rspell"]
        t2_recs[i]["rdur"][5] = [1, 0, 0, 1 << 5]
        t2_recs[i]["ndur"][12] = [1, 3, 0, (1 << 5) | (1 << 6)]
        if st == 4:
            # Stage::EndDurations: Done (75, cell=0), shield (76, cell=12), weaken (79, cell=40), drain (86, cell=0)
            ks = [(0, 75, 5.0, 0.45), (12, 76, 10.0, 0.60), (40, 79, 3.0, 0.50), (0, 86, 2.0, 0.55)]
        elif st == 5:
            # Stage::CardSettlement: PickOffer A=27 (shield) vs B=30 (weaken) on slot 96!
            ks = [(27, 96, 14.0, 0.65), (30, 96, 6.0, 0.40)]
        elif st == 3:
            ks = [(0, 67, 8.0, 0.55), (0, 73, 12.0, 0.60)]
        else:
            ks = [(0, 0, 10.0, 0.5), (0, 1, 10.0, 0.4)]
        t2_recs[i]["kids"] = len(ks)
        for cell, slot, kn, kq in ks:
            k = np.zeros(1, dtype=L.KID_DTYPE)[0]
            k["cell"] = cell
            k["slot"] = slot
            k["n"] = kn
            k["q"] = kq
            kids_list.append(k)
    kids_arr = np.array(kids_list, dtype=L.KID_DTYPE)
    L.write_mla2(os.path.join(root_dir, "t2", "chunk_0000.bin"), t2_recs, kids_arr)
    L.write_mlrs(os.path.join(root_dir, "t2", "chunk_0000.rosters"), rosters)

    # 3. MLAE v2 (t1e/)
    e_rows = []
    for g in range(n_e_groups):
        r = np.zeros(1, dtype=L.MLAE_DTYPE_S50)[0]
        r["kind"] = 0
        r["side"] = g % 2
        r["roster_idx"] = g % 2
        r["visits"] = 20.0
        r["q"] = 0.5
        r["sv"] = 0.5
        r["prior"] = 0.5
        r["scal"] = rng.uniform(0.0, 0.5, size=L.N_GLOBAL_SCALARS_S50).astype(np.float32)
        r["c0"][0] = 1
        r["c0"][SL.CELLS - 1] = 27
        r["spell"][0, 27] = 1
        r["dur"][5] = [1, 0, 0, 1 << 5]
        e_rows.append(r)
        for c_i in range(4):
            ch = np.zeros(1, dtype=L.MLAE_DTYPE_S50)[0]
            ch["kind"] = 1
            ch["side"] = g % 2
            ch["roster_idx"] = g % 2
            ch["visits"] = float(8 - c_i)
            ch["q"] = float(0.7 - 0.1 * c_i)
            ch["sv"] = float(0.65 - 0.1 * c_i)
            ch["prior"] = 0.25
            ch["scal"] = r["scal"].copy()
            ch["c0"][c_i + 1] = 1
            ch["c1"][c_i + 1] = 1 << (c_i % 3)
            ch["spell"][0, 30] = 1
            ch["dur"][c_i + 1] = [1, 3, 1, (1 << 5) | (1 << 6)]
            e_rows.append(ch)
    L.write_mlae(os.path.join(root_dir, "t1e", "chunk_0000.bin"), np.array(e_rows, dtype=L.MLAE_DTYPE_S50))
    L.write_mlrs(os.path.join(root_dir, "t1e", "chunk_0000.rosters"), rosters)


class TestSpellsNN(unittest.TestCase):
    def test_frozen_s50_k98_d16_and_spell_taxonomy(self):
        """Verify canonical 46-spell order, Wave-1 mask, s50/k98/d16 constants, NECRO_MANA, and v2 binary roundtrip."""
        self.assertEqual(L.NUM_SPELLS, 46)
        self.assertEqual(L.N_GLOBAL_SCALARS_S50, 50)
        self.assertEqual(L.LV_SLOTS_SPELLS_K98, 98)
        self.assertLessEqual(L.LV_SLOTS_SPELLS_K98, 128)
        self.assertEqual(L.D_UNIT, 15)
        self.assertEqual(L.D_UNIT_SPELLS, 16)
        self.assertEqual(L.D_UNIT_PAD, 16)
        self.assertEqual(len(L.WAVE1_SPELL_IDS), 12)
        self.assertEqual(L.SPELL_NAMES[27], "shield")
        self.assertEqual(L.SPELL_NAMES[36], "wing_clip")
        self.assertEqual(L.SPELL_NAMES[37], "drain")
        self.assertEqual(L.SPELL_NAMES[44], "mana_well")
        self.assertEqual(L.SPELL_NAMES[45], "repeat")
        self.assertEqual(L.SPELL_META_TABLE.shape, (46, 8))

        # Cross-check every spell's (cost, cantrip, duration, count) against minions-python if available
        py_rules_root = "/home/matir/playground/minions-python"
        if os.path.isdir(py_rules_root):
            if py_rules_root not in sys.path:
                sys.path.insert(0, py_rules_root)
            from minions.rules.spells import SPELLS
            for idx, name in enumerate(L.SPELL_NAMES):
                sp = SPELLS[name]
                row = L.SPELL_META_TABLE[idx]
                self.assertEqual(int(row[0]), int(sp.mana_cost), f"cost mismatch on {name}")
                self.assertEqual(int(row[1]), int(sp.cantrip), f"cantrip mismatch on {name}")
                self.assertEqual(int(row[2]), int(sp.duration), f"duration mismatch on {name}")
                self.assertAlmostEqual(float(row[3]), float(sp.count) / 10.0, places=6, msg=f"count mismatch on {name}")

        # Verify FLAG2_WARD maps to stat_vec[15] when d_unit=16, leaving d_unit=15 untouched
        u = np.zeros(2, dtype=L.UNIT_DEF_DTYPE)
        u[0] = (1, 4, 1, 1, 3, 0, L.UNIT_FLAG_FLYING | L.UNIT_FLAG_PERSISTENT | L.UNIT_FLAG_OCCUPIED, L.FLAG2_WARD)
        u[1] = L.NECRO_SPECS_SPELLS["mana"][0]
        v15 = L.unit_defs_to_stat_vecs(u, d_unit=15)
        v16 = L.unit_defs_to_stat_vecs(u, d_unit=16)
        self.assertEqual(v15.shape, (2, 15))
        self.assertEqual(v16.shape, (2, 16))
        np.testing.assert_array_equal(v16[:, :15], v15)
        self.assertEqual(float(v16[0, 15]), 1.0)
        self.assertEqual(float(v16[1, 15]), 0.0)
        self.assertTrue(bool(u[1]["flags2"] & L.FLAG2_INF_MANA))

        # Verify v2 MSTA/MLA2/MLAE binary version=2 + roundtrip + mixed v1/v2 loading
        with tempfile.TemporaryDirectory() as td:
            d_v2 = os.path.join(td, "gen_v2")
            d_v1 = os.path.join(td, "gen_v1")
            _make_synth_v2_dir(d_v2, seed=11)
            # Check version == 2 on all 3 v2 chunk files
            for sub, magic, exp_sz in (
                ("t1", L.MSTA_MAGIC, L.MSTA_REC_BYTES_S50),
                ("t2", L.MLA2_MAGIC, L.MLA2_REC_BYTES_S50),
                ("t1e", L.MLAE_MAGIC, L.MLAE_REC_BYTES_S50),
            ):
                p = os.path.join(d_v2, sub, "chunk_0000.bin")
                with open(p, "rb") as f:
                    hdr = f.read(16)
                self.assertEqual(hdr[:4], magic)
                ver, _cnt, rec_b = np.frombuffer(hdr[4:16], "<u4")
                self.assertEqual(int(ver), L.ARB_BIN_VERSION_SPELLS)
                self.assertEqual(int(rec_b), exp_sz)

            # Write a v1 s36 chunk dir to verify mixed v1+v2 upgrade loading into s50
            rosters_v1 = np.array([L.make_classic_mlrs_entry()], dtype=L.MLRS_V2_DTYPE)
            m1 = np.zeros(4, dtype=L.MSTA_DTYPE_S36)
            m1["visits"] = 50
            m1["target"] = 0.5
            L.write_msta(os.path.join(d_v1, "t1", "chunk_0000.bin"), m1)
            L.write_mlrs(os.path.join(d_v1, "t1", "chunk_0000.rosters"), rosters_v1)

            bank = L.RosterBank(d_unit=L.D_UNIT_SPELLS)
            r1, rids1, _ = L.load_t1_arb([d_v1, d_v2], bank, n_scalars=L.N_GLOBAL_SCALARS_S50)
            self.assertEqual(len(r1), 4 + 16)
            self.assertEqual(r1["rspell"].shape, (20, 4, 46))
            self.assertEqual(r1["rdur"].shape, (20, SL.CELLS, 4))
            self.assertEqual(int(r1["rspell"][:4].sum()), 0)
            self.assertGreater(int(r1["rspell"][4:].sum()), 0)

            r2, k2, rids2 = L.load_t2_arb([d_v2], bank, n_scalars=L.N_GLOBAL_SCALARS_S50)
            self.assertEqual(r2["nspell"].shape, (24, 4, 46))
            self.assertEqual(r2["ndur"].shape, (24, SL.CELLS, 4))
            es, _, _ = L.ArbESet.from_dirs([d_v2], bank, "cpu", n_scalars=L.N_GLOBAL_SCALARS_S50)
            self.assertTrue(es.has_spells)
            rsp_e, rdr_e = es.root_spell_rows_dev(torch.arange(es.n))
            self.assertEqual(tuple(rsp_e.shape), (es.n, 4, 46))
            self.assertEqual(tuple(rdr_e.shape), (es.n, SL.CELLS, 4))
            self.assertGreater(int(rsp_e.sum().item()), 0)

    def test_w1_joint_softmax_stage4_and_stage5_gradients(self):
        """W1 [SHOWSTOPPER FIX]: Verify non-zero policy gradient on PickOffer(A, B) (kcell=A != B),
        DiscardSpell (kcell=s1 != s2), and EndDurations (hexes + Done) competing in ONE joint softmax."""
        t0, net1, trunk, t2 = _make_random_s50_models(c1=24, b1=1, c2=16, b2=1, seed=101, init_spell_receivers=True)
        t0.train()
        trunk.train()
        t2.train()

        bank = L.RosterBank(d_unit=L.D_UNIT_SPELLS)
        rosters = np.array([L.make_classic_mlrs_entry(necro_p0="mana", necro_p1="basic")], dtype=L.MLRS_V2_DTYPE)
        pair_ids = bank.add_mlrs_array(rosters)
        bank.to_device("cpu")

        # Build 3 records:
        #   rec 0: stage=5 CardSettlement PickOffer(A=27 shield, B=30 weaken) -> kcell 27 vs 30
        #   rec 1: stage=5 CardSettlement DiscardSpell(s1=27 shield, s2=33 freeze_ray) -> kcell 27 vs 33
        #   rec 2: stage=4 EndDurations: Done(75,0), shield(76,14), weaken(79,82), drain(86,0)
        recs = np.zeros(3, dtype=L.MLA2_DTYPE_S50)
        recs["roster_idx"] = 0
        recs["side"] = 0
        recs["sink"] = 1
        recs["n"] = 20.0
        recs["q"] = 0.55
        recs["rboard"][:, 0] = 1
        recs["rboard"][:, SL.CELLS - 1] = 27
        recs["rspell"][:, 0, 27] = 1
        recs["rspell"][:, 0, 30] = 1
        recs["rspell"][:, 0, 33] = 1
        recs["rspell"][0, 3, 27] = 1
        recs["rspell"][0, 3, 30] = 1
        recs["nspell"] = recs["rspell"]
        recs["stage"] = [5, 5, 4]
        recs["kids"] = [2, 2, 4]

        kids_spec = [
            # rec 0 (PickOffer A=27 vs B=30)
            (27, L.LV_SETTLE_PICK_OFFER_SLOT, 15.0, 0.7),
            (30, L.LV_SETTLE_PICK_OFFER_SLOT, 5.0, 0.3),
            # rec 1 (DiscardSpell 27 vs 33)
            (27, L.LV_SETTLE_DISCARD_SPELL_SLOT, 12.0, 0.6),
            (33, L.LV_SETTLE_DISCARD_SPELL_SLOT, 4.0, 0.4),
            # rec 2 (EndDurations: Done, shield@14, weaken@82, drain@0)
            (0, L.LV_END_DUR_DONE_SLOT, 8.0, 0.45),
            (14, L.LV_END_DUR_CAT4A_BASE + 0, 10.0, 0.65),
            (82, L.LV_END_DUR_CAT4A_BASE + 3, 6.0, 0.55),
            (0, L.LV_END_DUR_DRAIN_SLOT, 3.0, 0.50),
        ]
        kids = np.zeros(len(kids_spec), dtype=L.KID_DTYPE)
        for i, (c, sl, kn, kq) in enumerate(kids_spec):
            kids[i]["cell"] = c
            kids[i]["slot"] = sl
            kids[i]["n"] = kn
            kids[i]["q"] = kq

        rids = bank.map_records(pair_ids, recs["roster_idx"], recs["side"])
        ds = L.ArbT2Set(recs, kids, rids, bank, "cpu", lv_slots=L.LV_SLOTS_SPELLS_K98)
        idx = torch.arange(3, dtype=torch.long)

        for prn in (False, True):
            for p in list(t0.parameters()) + list(net1.parameters()) + list(t2.parameters()):
                p.grad = None
            lp, lv, ln, h_tgt = L.losses_arb(t0, trunk, t2, ds, idx, grad_trunk=True, per_record_norm=prn)
            # Under the buggy per-cell grouping, PickOffer/DiscardSpell had log_softmax == 0 and h_tgt == 0!
            self.assertGreater(float(h_tgt.item()), 0.5, f"W1 failed (per_record_norm={prn}): entropy collapsed to {h_tgt.item()}")
            self.assertGreater(float((lp - h_tgt).item()), 1e-6, f"W1 failed: zero policy excess loss!")
            lp.backward()

            # Verify strictly non-zero gradients on PickOffer, DiscardSpell, EndDurations, and SpellEncoder!
            self.assertGreater(float(t2.spell_gather.q_pick.weight.grad.abs().max()), 1e-6)
            self.assertGreater(float(t2.spell_gather.q_disc.weight.grad.abs().max()), 1e-6)
            self.assertGreater(float(t2.spell_gather.q_dur.weight.grad.abs().max()), 1e-6)
            self.assertGreater(float(t2.spell_gather.b_proj.weight.grad.abs().max()), 1e-6)
            self.assertGreater(float(t2.spell_gather.k_proj.weight.grad.abs().max()), 1e-6)
            self.assertGreater(float(t2.spell_enc.spell_emb.grad.abs().max()), 1e-6)
            self.assertGreater(float(t2.kid.weight.grad[L.LV_END_DUR_DONE_SLOT].abs().max()), 1e-6)
            self.assertGreater(float(t2.kid.weight.grad[L.LV_END_DUR_CAT4A_BASE].abs().max()), 1e-6)
            self.assertGreater(float(t2.kid.weight.grad[L.LV_END_DUR_DRAIN_SLOT].abs().max()), 1e-6)

        # Also check exact PickOffer-only gradient (1 single record with kcell=27 and kcell=30):
        idx_pick = torch.tensor([0], dtype=torch.long)
        for p in t2.parameters():
            p.grad = None
        lp_pick, _, _, h_pick = L.losses_arb(t0, trunk, t2, ds, idx_pick, grad_trunk=False, per_record_norm=True)
        # Expected target entropy of [15/20, 5/20] = [0.75, 0.25]: -(0.75*ln(0.75) + 0.25*ln(0.25)) ~= 0.562335
        self.assertAlmostEqual(float(h_pick.item()), -(0.75 * np.log(0.75) + 0.25 * np.log(0.25)), places=5)
        lp_pick.backward()
        self.assertGreater(float(t2.spell_gather.q_pick.weight.grad.abs().max()), 1e-6)
        self.assertGreater(float(t2.spell_gather.b_proj.weight.grad[4:6].abs().max()), 1e-6)

    def test_w2_spatial_parity_offer_ab_symmetry_and_trt_uint8_rule(self):
        """W2: Verify < 1e-5 compact ONNX parity across all 98 slots + tier2_energy.onnx + forward_energy_factored,
        exact Offer A/B permutation symmetry (bit-for-bit in eager AND ORT), and automated TRT-10 UINT8 graph checks."""
        t0, net1, trunk, t2 = _make_random_s50_models(c1=32, b1=1, c2=24, b2=1, seed=202, init_spell_receivers=True)
        t0.eval()
        net1.eval()
        trunk.eval()
        t2.eval()

        with tempfile.TemporaryDirectory() as td:
            L.export_onnx_arb(t0, trunk, t2, td, dev="cpu", folded=True, compact=True, split_ehead=True)

            # 1. Automated TRT-10 UINT8 graph-node assertion on tier1.onnx, tier2.onnx, tier2_energy.onnx
            for fn, exp_u8 in (
                ("tier1.onnx", {"rspell", "rdur"}),
                ("tier2.onnx", {"nfinal", "nflags", "nreinf", "nspell", "ndur"}),
                ("tier2_energy.onnx", {"nfinal", "nflags", "nreinf", "nspell", "ndur"}),
            ):
                fp = os.path.join(td, fn)
                m = onnx.load(fp)
                got_u8 = {
                    vi.name
                    for vi in m.graph.input
                    if vi.type.tensor_type.elem_type == onnx.TensorProto.UINT8
                }
                self.assertEqual(got_u8, exp_u8, f"{fn} UINT8 input mismatch: {got_u8} vs {exp_u8}")
                REX.assert_onnx_no_uint8_shape_ops(fp)

            # 2. Full PyTorch FP32 + CPU ORT parity across ALL 98 slots & tier2_energy.onnx
            res = REX.verify_folded_parity(t0, trunk, t2, td, batch=4, seed=20261210, pt_tol=1e-5)
            for k, v in res["pt"].items():
                self.assertLess(v, 1e-5, f"W2 folded FP32 parity failed on {k}: {v}")

            # 3. forward_energy_factored == forward_energy == T2NetArb.forward energy with non-zero spells/durs
            rng = np.random.default_rng(303)
            case = REX._build_parity_batch(rng, batch=4, d_unit=L.D_UNIT_SPELLS, n_scalars=50, lv_slots=98)
            with torch.no_grad():
                rs_t = torch.from_numpy(case["roster_static"])
                rtbl_t = torch.from_numpy(case["rtbl"])
                rn_t = torch.from_numpy(case["rnecro"])
                rb_t = torch.from_numpy(case["rboard"])
                rt_t = torch.from_numpy(case["rterr"])
                rr_t = torch.from_numpy(case["rreinf"])
                rsc_t = torch.from_numpy(case["rscal"])
                rsp_t = torch.from_numpy(case["rspell"])
                rdr_t = torch.from_numpy(case["rdur"])
                nf_t = torch.from_numpy(case["nfinal"])
                nfl_t = torch.from_numpy(case["nflags"])
                nr_t = torch.from_numpy(case["nreinf"])
                nsc_t = torch.from_numpy(case["nscal"])
                nsp_t = torch.from_numpy(case["nspell"])
                ndr_t = torch.from_numpy(case["ndur"])
                ctx, slot = t0(rs_t)
                h, bp, _ = trunk.forward_trunk_with_base(rb_t, rt_t, rsc_t, rr_t, rtbl_t, ctx, rnecro=rn_t, rspell=rsp_t, rdur=rdr_t)
                _, _, _, ex = t2(h, rb_t, rt_t, rtbl_t, ctx, slot, nf_t, nfl_t, nr_t, nsc_t, rnecro=rn_t, base_p=bp, rdur=rdr_t, ndur=ndr_t, nspell=nsp_t)
                grp = torch.arange(4, dtype=torch.long)
                planes = t2.expand_planes(rb_t, rt_t, rtbl_t, nf_t, nfl_t, rnecro=rn_t)
                e_dir = t2.forward_energy(h, grp, planes, nsc_t, nr_t, rtbl_t, ctx, rdur_roots=rdr_t, nspell=nsp_t, ndur=ndr_t)
                e_fac = t2.forward_energy_factored(h, bp, ctx, rtbl_t, grp, nf_t, nfl_t, nsc_t, nr_t, rnecro_roots=rn_t, rdur_roots=rdr_t, nspell=nsp_t, ndur=ndr_t)
                self.assertLess(float((e_fac - e_dir).abs().max()), 1e-6)
                self.assertLess(float((e_fac - ex[:, 1]).abs().max()), 1e-6)

            # 4. Exact Offer A/B permutation symmetry & zero spatial aliasing on global slots!
            with torch.no_grad():
                # Test A=27 (shield) vs B=30 (weaken) in both eager T2NetArb and compact ONNX ORT
                sp_ab = torch.zeros((2, 4, 46), dtype=torch.uint8)
                # Row 0: offered = (27, 30); Row 1: offered = (30, 27) -> identical offer_mask!
                sp_ab[0, 3, 27] = 1
                sp_ab[0, 3, 30] = 1
                sp_ab[1, 3, 30] = 1
                sp_ab[1, 3, 27] = 1
                rb2 = rb_t[:1].repeat(2, 1)
                rt2 = rt_t[:1].repeat(2, 1)
                rtbl2 = rtbl_t[:1].repeat(2, 1, 1)
                rn2 = rn_t[:1].repeat(2, 1, 1)
                ctx2 = ctx[:1].repeat(2, 1)
                slot2 = slot[:1].repeat(2, 1, 1)
                h2 = h[:1].repeat(2, 1, 1, 1)
                nf2 = nf_t[:1].repeat(2, 1)
                nfl2 = nfl_t[:1].repeat(2, 1)
                nr2 = nr_t[:1].repeat(2, 1, 1)
                nsc2 = nsc_t[:1].repeat(2, 1)
                rdr2 = rdr_t[:1].repeat(2, 1, 1)
                ndr2 = ndr_t[:1].repeat(2, 1, 1)

                lg2, vl2, _, _ = t2(h2, rb2, rt2, rtbl2, ctx2, slot2, nf2, nfl2, nr2, nsc2, rnecro=rn2, rdur=rdr2, ndur=ndr2, nspell=sp_ab)
                lg2_3 = lg2.reshape(2, SL.CELLS, 98)
                vl2_3 = vl2.reshape(2, SL.CELLS, 98)
                # Swapping A and B swaps (logit(27), logit(30)) bit-for-bit!
                self.assertEqual(float(lg2_3[0, 27, 96]), float(lg2_3[1, 27, 96]))
                self.assertEqual(float(lg2_3[0, 30, 96]), float(lg2_3[1, 30, 96]))
                self.assertNotEqual(float(lg2_3[0, 27, 96]), float(lg2_3[0, 30, 96]))
                # Global non-card slots (75, 86, 93, 94) are 100% invariant to spatial hex index `cell`!
                for gslot in (75, 86, 93, 94):
                    self.assertLess(float((lg2_3[0, :, gslot] - lg2_3[0, 0, gslot]).abs().max()), 1e-6)
                    self.assertLess(float((vl2_3[0, :, gslot] - vl2_3[0, 0, gslot]).abs().max()), 1e-6)

                # Zero spatial aliasing proof on slot 96: set spell_meta & spell_emb equal for spells 27 & 30
                # -> slot 96 must output identical logits at cell=27 and cell=30 even though hex 27 != hex 30 on board!
                t2_sym = copy.deepcopy(t2).eval()
                t2_sym.spell_enc.spell_meta[30].copy_(t2_sym.spell_enc.spell_meta[27])
                t2_sym.spell_enc.spell_emb[30].copy_(t2_sym.spell_enc.spell_emb[27])
                lg_s, vl_s, _, _ = t2_sym(h2[:1], rb2[:1], rt2[:1], rtbl2[:1], ctx2[:1], slot2[:1], nf2[:1], nfl2[:1], nr2[:1], nsc2[:1], rnecro=rn2[:1], rdur=rdr2[:1], ndur=ndr2[:1], nspell=sp_ab[:1])
                lg_s3 = lg_s.reshape(1, SL.CELLS, 98)
                vl_s3 = vl_s.reshape(1, SL.CELLS, 98)
                self.assertLess(abs(float(lg_s3[0, 27, 96] - lg_s3[0, 30, 96])), 1e-6)
                self.assertLess(abs(float(vl_s3[0, 27, 96] - vl_s3[0, 30, 96])), 1e-6)

            # Verify ORT PickOffer A/B symmetry too
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            s_t0 = ort.InferenceSession(os.path.join(td, "t0.onnx"), so, providers=["CPUExecutionProvider"])
            s_t1 = ort.InferenceSession(os.path.join(td, "tier1.onnx"), so, providers=["CPUExecutionProvider"])
            s_t2 = ort.InferenceSession(os.path.join(td, "tier2.onnx"), so, providers=["CPUExecutionProvider"])
            t0c, _t0s, rf, rr, rtbl16, sfc, stb = s_t0.run(None, {"roster_static": case["roster_static"][:1], "rnecro": case["rnecro"][:1]})
            _v1, yh = s_t1.run(None, {
                "rboard": case["rboard"][:1], "rterr": case["rterr"][:1], "rscal": case["rscal"][:1],
                "rreinf": case["rreinf"][:1], "rtbl": case["rtbl"][:1], "rt0_ctx": t0c,
                "rnecro": case["rnecro"][:1], "rspell": sp_ab[:1].numpy(), "rdur": case["rdur"][:1],
            })
            ut0 = L.pack_ut0_tensors(rf, rr, rtbl16, sfc, stb)
            kp_ab = L.pack_arb_compact_kids(np.array([27 * 98 + 96, 30 * 98 + 96], dtype=np.int32), lv_slots=98)
            kp_ba = L.pack_arb_compact_kids(np.array([30 * 98 + 96, 27 * 98 + 96], dtype=np.int32), lv_slots=98)
            base_f = {
                "yh_base": yh, "ut0_pack": ut0, "hidx": np.array([0], dtype=np.int32),
                "nfinal": case["nfinal"][:1].astype(np.uint8), "nflags": case["nflags"][:1].astype(np.uint8),
                "nreinf": case["nreinf"][:1].astype(np.uint8), "nscal": case["nscal"][:1].astype(np.float16),
                "nspell": sp_ab[:1].numpy(), "ndur": case["ndur"][:1],
            }
            _, lv_ab = s_t2.run(None, base_f | {"k_pack": kp_ab})
            _, lv_ba = s_t2.run(None, base_f | {"k_pack": kp_ba})
            np.testing.assert_array_equal(lv_ab[0], lv_ba[1])
            np.testing.assert_array_equal(lv_ab[1], lv_ba[0])

    def test_lossless_upgrade_to_spells_synthetic_and_cli_training(self):
        """End-to-end test: train/export synthetic s36/k73/d15 checkpoint with opt.pt,
        upgrade via `upgrade_to_spells.py --verify` to s50/k98/d16, then run a real CLI training step
        on v2 data with warm opt.pt reload and verify holdout stage 4/5 metrics + ONNX export."""
        with tempfile.TemporaryDirectory() as td:
            src_dir = os.path.join(td, "src_s36")
            dst_dir = os.path.join(td, "dst_s50")
            data_dir = os.path.join(td, "data_v2")
            out_dir = os.path.join(td, "gen_s1")
            os.makedirs(src_dir)

            # Build a realistic s36/k73/d15 source checkpoint + opt.pt
            saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
            try:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
                torch.manual_seed(55)
                t0_s = L.RosterT0Net(d_unit=15)
                n1_s = L.PosNetArb(32, 1, d_unit=15, n_global_scalars=36, per_side_necro=True)
                tr_s = L.TrunkArb(n1_s)
                t2_s = L.T2NetArb(
                    32, 24, 1, lview=True, energy_arch="conv3x3_pool", vhead_res=True, kid_move_gather=True,
                    d_unit=15, n_global_scalars=36, per_side_necro=True, lv_slots=73,
                )
                # Populate realistic AdamW state in opt.pt via 1 dummy step
                main_named = (
                    [(f"t0.{n}", p) for n, p in t0_s.named_parameters()]
                    + [(f"t2.{n}", p) for n, p in t2_s.named_parameters()]
                    + [(f"net1.{n}", p) for n, p in n1_s.named_parameters()]
                )
                groups, g_names, g_shapes, _ = L._build_opt_groups([("main", main_named, 1.5e-4)], 1e-4, True)
                opt = torch.optim.AdamW(groups, lr=1.5e-4, weight_decay=1e-4)
                for p in list(t0_s.parameters()) + list(n1_s.parameters()) + list(t2_s.parameters()):
                    p.grad = torch.randn_like(p) * 0.01
                opt.step()
                opt_compat = L._opt_compat_dict(
                    g_names, g_shapes, 1.5e-4, 1e-4, True, True, [1.0, 1.0, 1.0], False, False,
                    L._bn_stats_crc(n1_s, t2_s, t0_s),
                )
                torch.save(t0_s.state_dict(), os.path.join(src_dir, "t0.pt"))
                torch.save(n1_s.state_dict(), os.path.join(src_dir, "net.pt"))
                torch.save(t2_s.state_dict(), os.path.join(src_dir, "t2.pt"))
                torch.save({"compat": opt_compat, "state_dict": opt.state_dict()}, os.path.join(src_dir, "opt.pt"))
                L.export_onnx_arb(t0_s, tr_s, t2_s, src_dir, dev="cpu", folded=True, compact=True, split_ehead=True)
                with open(os.path.join(src_dir, "meta.json"), "w") as f:
                    json.dump({
                        "arb_roster": True, "t1_arch": "pos:32x1", "arch": "24x1", "norm": "bn",
                        "gpool": True, "gpool_se": True, "energy_arch": "conv3x3_pool",
                        "vhead_res": True, "kid_move_gather": True, "d_unit": 15,
                        "n_global_scalars": 36, "lv_slots": 73, "per_side_necro": True, "adv_necro_sel": True,
                    }, f)
            finally:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

            # Run lossless surgery + verification
            res = US.upgrade_dir(src_dir, dst_dir, verify=True, seed=20261210)
            self.assertEqual(len(res["widened_params"]), 7)
            self.assertTrue(res["verify"]["opt"]["warm_loaded"])
            for k, v in res["verify"]["fp32"].items():
                self.assertLess(v, 1e-6, f"upgrade_to_spells FP32 diff on {k}: {v}")

            # Generate synthetic v2 training data and run CLI learner warm-started from dst_dir!
            _make_synth_v2_dir(data_dir, seed=88, n_t1=16, n_t2=36, n_e_groups=8)
            cmd = [
                sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "minions_lattice_learner.py"),
                "--arb-roster", "--spells-enabled",
                "--data", data_dir,
                "--t0", os.path.join(dst_dir, "t0.pt"),
                "--t1", os.path.join(dst_dir, "net.pt"),
                "--init", os.path.join(dst_dir, "t2.pt"),
                "--opt-init", os.path.join(dst_dir, "opt.pt"),
                "--t1-arch", "pos:32x1", "--arch", "24x1",
                "--norm", "bn", "--gpool", "--gpool-se", "--vhead-res", "--kid-move-gather",
                "--energy-arch", "conv3x3_pool", "--energy-target", "pairwise_ver",
                "--t2-per-record-norm", "--adam-no-decay-1d",
                "--lr", "1.5e-4", "--wd", "1e-4",
                "--epochs", "1", "--batch", "8", "--t1-batch", "8", "--energy-batch", "4",
                "--bn-recal", "2", "--energy-bn-recal", "2", "--holdout-every", "4",
                "--out", out_dir,
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["MINIONS_N"] = str(SL.N)
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"CLI learner failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            with open(os.path.join(out_dir, "meta.json")) as f:
                meta = json.load(f)
            with open(os.path.join(out_dir, "lattice.json")) as f:
                lat = json.load(f)
            self.assertTrue(meta.get("opt_warm_loaded"), f"Expected opt_warm_loaded=True, stdout:\n{proc.stdout}")
            self.assertTrue(meta.get("spells_enabled") and lat.get("spells_enabled"))
            self.assertEqual(lat.get("lv_slots"), 98)
            self.assertEqual(lat.get("n_global_scalars"), 50)
            self.assertEqual(lat.get("d_unit"), 16)
            for fn in ("tier1.onnx", "tier2.onnx", "tier2_energy.onnx"):
                REX.assert_onnx_no_uint8_shape_ops(os.path.join(out_dir, fn))

    def test_m1_wave2_constants_and_7_stage_pcb_gradients(self):
        """M1 regression: Verify Wave-2 constants (19 spells, 54 cards), 7-stage stage_weights padding,
        and that stage == 6 (PostCombatBoard) groups all kids into group_cell = 0 with non-zero gradients
        across all 7 stages (0..=6)."""
        self.assertEqual(L.CAT3_SPELL_IDS, (20, 21, 22, 23, 24, 25, 26))
        self.assertEqual(len(L.WAVE2_SPELL_IDS), 19)
        self.assertEqual(L.WAVE2_SPELL_MASK, L.WAVE1_SPELL_MASK | L.CAT3_SPELL_MASK)
        self.assertEqual(bin(L.WAVE2_SPELL_MASK).count("1"), 19)
        w2_copies = sum(int(round(float(L.SPELL_META_TABLE[i, 3]) * 10)) for i in L.WAVE2_SPELL_IDS)
        self.assertEqual(w2_copies, 54)
        self.assertEqual(len(L.parse_stage_weights("1,1,1,1,1,1,1.5")), 7)

        t0, net1, trunk, t2 = _make_random_s50_models(c1=24, b1=1, c2=16, b2=1, seed=2026, init_spell_receivers=True)
        t0.train()
        trunk.train()
        t2.train()

        bank = L.RosterBank(d_unit=L.D_UNIT_SPELLS)
        rosters = np.array([L.make_classic_mlrs_entry(necro_p0="mana", necro_p1="basic")], dtype=L.MLRS_V2_DTYPE)
        pair_ids = bank.add_mlrs_array(rosters)
        bank.to_device("cpu")

        # Build 7 records covering every stage 0..=6:
        #   0=Fates, 1=Moves, 2=Spawns, 3=PickNecro, 4=EndDurations, 5=CardSettlement, 6=PostCombatBoard
        recs = np.zeros(7, dtype=L.MLA2_DTYPE_S50)
        recs["roster_idx"] = 0
        recs["side"] = 0
        recs["sink"] = 1
        recs["n"] = 20.0
        recs["q"] = 0.55
        recs["rboard"][:, 44] = 1
        recs["rboard"][:, SL.CELLS - 1] = 27
        recs["rspell"][:, 0, 20] = 1
        recs["rspell"][:, 0, 27] = 1
        recs["rspell"][:, 0, 30] = 1
        recs["rspell"][5, 3, 27] = 1
        recs["rspell"][5, 3, 30] = 1
        recs["nspell"] = recs["rspell"]
        recs["stage"] = [0, 1, 2, 3, 4, 5, 6]

        stage_kids = [
            [(5, 0, 12.0, 0.6), (5, 1, 8.0, 0.4)],  # 0: Fates (per-cell)
            [(44, 3, 14.0, 0.65), (44, 4, 6.0, 0.35)],  # 1: Moves (per-cell)
            [(12, 41, 10.0, 0.6), (12, 42, 10.0, 0.5)],  # 2: Spawns (per-cell)
            [(0, 67, 11.0, 0.6), (0, 73, 9.0, 0.4)],  # 3: PickNecro
            [(0, L.LV_END_DUR_DONE_SLOT, 6.0, 0.45), (14, L.LV_END_DUR_CAT4A_BASE, 14.0, 0.65)],  # 4: EndDurations
            [(27, L.LV_SETTLE_PICK_OFFER_SLOT, 13.0, 0.6), (30, L.LV_SETTLE_PICK_OFFER_SLOT, 7.0, 0.4)],  # 5: CardSettlement
            # 6: PostCombatBoard — distinct kcell across PCB_DONE (0, 75), Necro move (44, 4), Minion spawns (14, 42) & (25, 41)
            [(0, L.LV_END_DUR_DONE_SLOT, 5.0, 0.45), (44, 4, 6.0, 0.55), (14, 42, 5.0, 0.60), (25, 41, 4.0, 0.50)],
        ]
        recs["kids"] = [len(ks) for ks in stage_kids]
        flat_kids = [k for ks in stage_kids for k in ks]
        kids = np.zeros(len(flat_kids), dtype=L.KID_DTYPE)
        for i, (c, sl, kn, kq) in enumerate(flat_kids):
            kids[i]["cell"] = c
            kids[i]["slot"] = sl
            kids[i]["n"] = kn
            kids[i]["q"] = kq

        rids = bank.map_records(pair_ids, recs["roster_idx"], recs["side"])
        ds = L.ArbT2Set(recs, kids, rids, bank, "cpu", lv_slots=L.LV_SLOTS_SPELLS_K98)

        # Stage 6 alone: must group all 4 kids across 3 distinct cells into ONE joint group (group_cell = 0)!
        idx_pcb = torch.tensor([6], dtype=torch.long)
        for p in t2.parameters():
            p.grad = None
        lp_pcb, _, _, h_pcb = L.losses_arb(t0, trunk, t2, ds, idx_pcb, grad_trunk=False, per_record_norm=True)
        probs_pcb = np.array([5.0, 6.0, 5.0, 4.0]) / 20.0
        exp_h_pcb = float(-(probs_pcb * np.log(probs_pcb)).sum())
        self.assertAlmostEqual(float(h_pcb.item()), exp_h_pcb, places=5)
        self.assertGreater(float((lp_pcb - h_pcb).item()), 1e-6)
        lp_pcb.backward()
        self.assertGreater(float(t2.kid.weight.grad[L.LV_END_DUR_DONE_SLOT].abs().max()), 1e-6)
        self.assertGreater(float(t2.move_gather.q.weight.grad.abs().max()), 1e-6)
        self.assertGreater(float(t2.spawn_gather.q_proj.weight.grad.abs().max()), 1e-6)

        # Full 7-stage batch with both 6-tuple (auto-padded to 7) and 7-tuple stage_weights:
        idx_all = torch.arange(7, dtype=torch.long)
        for sw in ((1.0, 1.0, 1.0, 1.0, 1.0, 1.2), (1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.5)):
            for p in list(t0.parameters()) + list(net1.parameters()) + list(t2.parameters()):
                p.grad = None
            lp_all, lv_all, ln_all, h_all = L.losses_arb(
                t0, trunk, t2, ds, idx_all, grad_trunk=True, per_record_norm=True, stage_weights=sw
            )
            self.assertGreater(float(h_all.item()), 0.5)
            (lp_all + lv_all + ln_all).backward()
            self.assertGreater(float(t2.kid.weight.grad[L.LV_END_DUR_DONE_SLOT].abs().max()), 1e-6)
            self.assertGreater(float(t2.move_gather.q.weight.grad.abs().max()), 1e-6)
            self.assertGreater(float(t2.spawn_gather.q_proj.weight.grad.abs().max()), 1e-6)
            self.assertGreater(float(t2.spell_gather.q_pick.weight.grad.abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
