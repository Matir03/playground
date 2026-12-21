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
                "--no-hash-holdout", "--energy-min-group-visits", "0",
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

    def test_full46_constants_d20_dur21_and_flags8_decoding(self):
        """Verify Full-46 constants (W3/W4/W5/Full-46 masks + NECRO_TERRAIN), d20 to_stat_vec_20,
        dur21 exact Byte 0/1/2/3 decoding (E1 terrain+blockade+Shield, atk_red*0.1, 1x vs 2x Doom + SoulCatcher),
        flags8 LUT/fates-key/infer_arb_scalar_cfg/fold_t2_arb_weights, and ut0_pack_dim."""
        # 1. Wave 3 / 4 / 5 / Full-46 spell counts & card deck totals
        for ids, mask, exp_n, exp_cards in (
            (L.WAVE1_SPELL_IDS, L.WAVE1_SPELL_MASK, 12, 32),
            (L.WAVE2_SPELL_IDS, L.WAVE2_SPELL_MASK, 19, 54),
            (L.WAVE3_SPELL_IDS, L.WAVE3_SPELL_MASK, 26, 68),
            (L.WAVE4_SPELL_IDS, L.WAVE4_SPELL_MASK, 35, 102),
            (L.WAVE5_SPELL_IDS, L.WAVE5_SPELL_MASK, 41, 114),
            (L.FULL_46_SPELL_IDS, L.FULL_46_SPELL_MASK, 46, 132),
        ):
            self.assertEqual(len(ids), exp_n)
            self.assertEqual(bin(mask).count("1"), exp_n)
            self.assertEqual(sum(1 << i for i in ids), mask)
            cards = sum(int(round(float(L.SPELL_META_TABLE[i, 3]) * 10)) for i in ids)
            self.assertEqual(cards, exp_cards)
        self.assertEqual(L.FULL_46_SPELL_MASK, (1 << 46) - 1)
        self.assertIn("terrain", L.NECRO_SPECS_SPELLS)
        self.assertNotIn("terrain", L.NECRO_SPECS)  # legacy 7-necro table untouched!
        t_def, t_inc, t_z = L.NECRO_SPECS_SPELLS["terrain"]
        self.assertEqual(int(t_def[7]), L.FLAG2_TERRAIN_MASK)
        self.assertEqual((t_inc, t_z), (2, 0))

        # 2. k104 / d20 / d_unit_pad / ut0_pack_dim
        self.assertEqual(L.LV_SLOTS_SPELLS_K104, 104)
        self.assertLess(L.LV_SLOTS_SPELLS_K104, 128)
        self.assertEqual(L.D_UNIT_SPELLS_FULL, 20)
        self.assertEqual(L.D_UNIT_PAD_FULL, 24)
        self.assertEqual(L.d_unit_pad_for(15), 16)
        self.assertEqual(L.d_unit_pad_for(16), 16)
        self.assertEqual(L.d_unit_pad_for(20), 24)
        self.assertEqual(L.ut0_pack_dim(48, d_unit=16), 75 * 48 + 1200)
        self.assertEqual(L.ut0_pack_dim(48, d_unit=20), 75 * 48 + 1392)

        # 3. d20 to_stat_vec_20 (4 native terrain_spawn bits after ward)
        u = np.zeros(5, dtype=L.UNIT_DEF_DTYPE)
        u[0] = (1, 4, 1, 1, 3, 0, L.UNIT_FLAG_FLYING | L.UNIT_FLAG_PERSISTENT | L.UNIT_FLAG_OCCUPIED, L.FLAG2_WARD | L.FLAG2_TERRAIN_FLOOD)
        u[1] = (2, 3, 2, 1, 4, 1, L.UNIT_FLAG_OCCUPIED, L.FLAG2_TERRAIN_FIRESTORM)
        u[2] = (2, 3, 2, 1, 4, 1, L.UNIT_FLAG_OCCUPIED, L.FLAG2_TERRAIN_EARTHQUAKE)
        u[3] = (2, 3, 2, 1, 4, 1, L.UNIT_FLAG_OCCUPIED, L.FLAG2_TERRAIN_WHIRLWIND)
        u[4] = L.NECRO_SPECS_SPELLS["terrain"][0]
        v16 = L.unit_defs_to_stat_vecs(u, d_unit=16)
        v20 = L.to_stat_vec_20(u)
        self.assertEqual(v20.shape, (5, 20))
        np.testing.assert_array_equal(v20[:, :16], v16)
        np.testing.assert_array_equal(v20[0, 15:20], [1.0, 0.0, 0.0, 1.0, 0.0])  # ghost: ward + flood
        np.testing.assert_array_equal(v20[1, 16:20], [1.0, 0.0, 0.0, 0.0])       # firestorm
        np.testing.assert_array_equal(v20[2, 16:20], [0.0, 1.0, 0.0, 0.0])       # earthquake
        np.testing.assert_array_equal(v20[3, 16:20], [0.0, 0.0, 0.0, 1.0])       # whirlwind
        np.testing.assert_array_equal(v20[4, 16:20], [1.0, 1.0, 1.0, 1.0])       # NECRO_TERRAIN: all 4!

        # 4. dur21 decoding exactness (Byte 0/1/2/3)
        b0_lut = L._make_dur_b0_lut()
        b2_lut = L._make_dur_b2_lut()
        fl_lut = L._make_dur_flags_lut()
        scale = torch.tensor(L.DUR_NUM_SCALE, dtype=torch.float32).view(1, 1, 3)

        # 4a. [0..10] bit-identical to W1/W2 dur10 on all valid W1/W2 bytes (def_shift 0..15, atk_red 0..31)
        rng = np.random.default_rng(4646)
        dur_w1 = torch.zeros((2, SL.CELLS, 4), dtype=torch.uint8)
        dur_w1[:, :, 0] = torch.from_numpy(rng.integers(0, 16, size=(2, SL.CELLS), dtype=np.uint8))
        dur_w1[:, :, 1] = torch.from_numpy(rng.integers(0, 256, size=(2, SL.CELLS), dtype=np.uint8))
        dur_w1[:, :, 2] = torch.from_numpy(rng.integers(0, 32, size=(2, SL.CELLS), dtype=np.uint8))
        dur_w1[:, :, 3] = torch.from_numpy(rng.integers(0, 256, size=(2, SL.CELLS), dtype=np.uint8))
        f10 = L.encode_dur_cells(dur_w1, fl_lut, scale)
        f21 = L.encode_dur_cells(dur_w1, fl_lut, scale, dur_b0_lut=b0_lut, dur_b2_lut=b2_lut)
        self.assertEqual(tuple(f10.shape), (2, SL.CELLS, 10))
        self.assertEqual(tuple(f21.shape), (2, SL.CELLS, 21))
        self.assertTrue(torch.equal(f21[:, :, :10], f10), "dur21[:, :, :10] must be bit-identical to W1/W2 dur10")
        self.assertEqual(float(f21[:, :, 10:].abs().max()), 0.0)

        # 4b. E1 same-hex terrain + blockade + Shield, 1x vs 2x Doom, atk_red * 0.1, and W5 banners
        dur_test = torch.zeros((1, SL.CELLS, 4), dtype=torch.uint8)
        # Cell 0: E1 same-hex Firestorm(1) + blockaded(1) -> tb_code=6 + Shield def_shift=3 -> 0x63, def_add=6
        dur_test[0, 0] = torch.tensor([0x63, 6, 0, (1 << 5) | (2 << 6)], dtype=torch.uint8)
        # Cell 1: Whirlwind(4) + blockaded(1) -> tb_code=9, def_shift=0 -> 0x90
        dur_test[0, 1] = torch.tensor([0x90, 0, 0, 0], dtype=torch.uint8)
        # Cell 2: atk_red=7 + 1x ImpendingDoom (bit 7 == 0) -> 7 | (1 << 5) = 0x27
        dur_test[0, 2] = torch.tensor([0, 0, 7 | (1 << 5), 0], dtype=torch.uint8)
        # Cell 3: atk_red=7 + 2x ImpendingDoom (bit 7 == 0) -> 7 | (2 << 5) = 0x47
        dur_test[0, 3] = torch.tensor([0, 0, 7 | (2 << 5), 0], dtype=torch.uint8)
        # Cell 4: W5 friendly banners (bit 7 == 1): taunt=1, sticky=1, undying=1, sc=2, abs=1
        b2_w5_a = 0x80 | 1 | (1 << 1) | (1 << 2) | (2 << 3) | (1 << 5)
        dur_test[0, 4] = torch.tensor([0x12, 3, b2_w5_a, 1], dtype=torch.uint8)
        # Cell 5: W5 friendly banners (bit 7 == 1): sc=1, abs=3 (distinct from cell 4!)
        b2_w5_b = 0x80 | (1 << 3) | (3 << 5)
        dur_test[0, 5] = torch.tensor([0, 0, b2_w5_b, 0], dtype=torch.uint8)

        out = L.encode_dur_cells(dur_test, fl_lut, scale, dur_b0_lut=b0_lut, dur_b2_lut=b2_lut)[0]
        # Cell 0: def_shift*0.25=0.75, def_add*0.1=0.6, has_shield=1, ward=2/3, firestorm=1, blockaded=1
        self.assertAlmostEqual(float(out[0, 0]), 0.75, places=6)
        self.assertAlmostEqual(float(out[0, 1]), 0.6, places=6)
        self.assertAlmostEqual(float(out[0, 8]), 1.0, places=6)
        self.assertAlmostEqual(float(out[0, 9]), 2.0 / 3.0, places=6)
        np.testing.assert_allclose(out[0, 10:15].numpy(), [1.0, 0.0, 0.0, 0.0, 1.0], atol=1e-6)
        # Cell 1: whirlwind=1, blockaded=1
        np.testing.assert_allclose(out[1, 10:15].numpy(), [0.0, 0.0, 0.0, 1.0, 1.0], atol=1e-6)
        # Cell 2 vs Cell 3: atk_red * 0.1 == 0.7 (NOT 7/5=1.4!), 1x Doom (0.5) != 2x Doom (1.0)
        self.assertAlmostEqual(float(out[2, 2]), 0.7, places=6)
        self.assertAlmostEqual(float(out[3, 2]), 0.7, places=6)
        self.assertAlmostEqual(float(out[2, 20]), 0.5, places=6)
        self.assertAlmostEqual(float(out[3, 20]), 1.0, places=6)
        self.assertEqual(float(out[2, 15:20].abs().max()), 0.0)
        # Cell 4: taunt=1, sticky=1, absorb=1/3, undying=1, soul_catcher=2/3, doom=0, atk_red=0
        self.assertEqual(float(out[4, 2]), 0.0)
        np.testing.assert_allclose(out[4, 15:21].numpy(), [1.0, 1.0, 1.0 / 3.0, 1.0, 2.0 / 3.0, 0.0], atol=1e-6)
        # Cell 5: taunt=0, sticky=0, absorb=1.0, undying=0, soul_catcher=1/3, doom=0
        np.testing.assert_allclose(out[5, 15:21].numpy(), [0.0, 0.0, 1.0, 0.0, 1.0 / 3.0, 0.0], atol=1e-6)

        # 5. flags8, _lview_fates_key, infer_arb_scalar_cfg, fold_t2_arb_weights (Carbon #1618 M8)
        fl8 = L._make_flags_lut(8)
        self.assertEqual(tuple(fl8.shape), (256, 8))
        self.assertEqual(float(fl8[L.NFLAG_ENEMY_DISPLACED_FROM, 6]), 1.0)
        self.assertEqual(float(fl8[L.NFLAG_ENEMY_DISPLACED_TO, 7]), 1.0)
        for planes_ch, exp_off in ((47, 28), (53, 32), (56, 34), (58, 34), (68, 42), (70, 42)):
            p = torch.zeros((1, planes_ch, SL.N, SL.N), dtype=torch.float32)
            p[0, exp_off + 0, 0, 0] = 1.0
            p[0, exp_off + 1, 0, 1] = 1.0
            p[0, exp_off + 2, 0, 2] = 1.0
            fk = L._lview_fates_key(p)
            self.assertEqual(int(fk[0, 0]), 1)
            self.assertEqual(int(fk[0, 1]), 2)
            self.assertEqual(int(fk[0, 2]), 4)

    def test_full46_forward_backward_8_stage_and_k104_gradients(self):
        """Verify Full-46 (s50/k104/d20/dur21/flags8) forward/backward, 8-stage (0..=7) stage_weights &
        joint softmax on stage 7 (CombatSpells), and non-zero gradients on k104 slots 98..104, dur21, flags8, d20."""
        self.assertEqual(len(L.parse_stage_weights("1,1,1,1,1,1,1.2,1.5")), 8)
        torch.manual_seed(4601)
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            t0 = L.RosterT0Net(d_unit=L.D_UNIT_SPELLS_FULL)
            net1 = L.PosNetArb(
                24, 1, d_unit=L.D_UNIT_SPELLS_FULL, n_global_scalars=L.N_GLOBAL_SCALARS_S50,
                per_side_necro=True, dur_feat_dim=L.DUR_FEAT_DIM_FULL,
            )
            trunk = L.TrunkArb(net1)
            t2 = L.T2NetArb(
                24, 16, 1, lview=True, energy_arch="conv3x3_pool", vhead_res=True, kid_move_gather=True,
                d_unit=L.D_UNIT_SPELLS_FULL, n_global_scalars=L.N_GLOBAL_SCALARS_S50, per_side_necro=True,
                lv_slots=L.LV_SLOTS_SPELLS_K104, dur_feat_dim=L.DUR_FEAT_DIM_FULL, flags_dim=L.FLAGS_DIM_FULL,
            )
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

        self.assertEqual(t2.t2_planes, 70)
        self.assertEqual(t2.flags_dim, 8)
        self.assertEqual(t2.dur_feat_dim, 21)
        self.assertEqual(t2.lv_slots, 104)
        self.assertEqual(tuple(t2.flags_lut.shape), (256, 8))
        self.assertEqual(tuple(t2.inp[0].weight.shape), (16, 24 + 70 + 50 + 40, 1, 1))
        self.assertEqual(tuple(t2.kid.weight.shape), (208, 16, 1, 1))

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

        t0.train()
        trunk.train()
        t2.train()

        bank = L.RosterBank(d_unit=L.D_UNIT_SPELLS_FULL)
        rosters = np.array([L.make_classic_mlrs_entry(necro_p0="terrain", necro_p1="mana")], dtype=L.MLRS_V2_DTYPE)
        rosters[0]["slots"][3]["flags2"] |= L.FLAG2_WARD | L.FLAG2_TERRAIN_FLOOD
        pair_ids = bank.add_mlrs_array(rosters)
        bank.to_device("cpu")

        # Build 8 records covering ALL 8 stages 0..=7 (stage 7 = CombatSpells with k104 spatial slots 98..103!)
        recs = np.zeros(8, dtype=L.MLA2_DTYPE_S50)
        recs["roster_idx"] = 0
        recs["side"] = 0
        recs["sink"] = 1
        recs["n"] = 20.0
        recs["q"] = 0.55
        recs["rboard"][:, 44] = 1
        recs["rboard"][:, SL.CELLS - 1] = 27
        recs["nflags"][:, 14] = L.NFLAG_ENEMY_DISPLACED_FROM
        recs["nflags"][:, 15] = L.NFLAG_ENEMY_DISPLACED_TO
        recs["rspell"][:, 0, [13, 14, 15, 16, 17, 18, 27, 30]] = 1
        recs["rspell"][5, 3, [27, 30]] = 1
        recs["nspell"] = recs["rspell"]
        recs["rdur"][:, 5] = [0x63, 3, 7 | (2 << 5), (1 << 5)]
        recs["ndur"][:, 12] = [0x91, 2, 0x80 | 0x2B, 1]
        recs["stage"] = [0, 1, 2, 3, 4, 5, 6, 7]

        stage_kids = [
            [(5, 0, 12.0, 0.6), (5, 1, 8.0, 0.4)],                                                       # 0: Fates
            [(44, 3, 14.0, 0.65), (44, 4, 6.0, 0.35)],                                                   # 1: Moves
            [(12, 41, 10.0, 0.6), (12, 42, 10.0, 0.5)],                                                  # 2: Spawns
            [(0, 67, 11.0, 0.6), (0, 74, 9.0, 0.4)],                                                     # 3: PickNecro (incl. terrain=7)
            [(0, L.LV_END_DUR_DONE_SLOT, 6.0, 0.45), (14, L.LV_END_DUR_CAT4A_BASE, 8.0, 0.6),
             (25, L.LV_TERRAIN_NORMALIZE_SLOT, 4.0, 0.55), (33, L.LV_IMPENDING_DOOM_SLOT, 2.0, 0.65)],   # 4: EndDurations
            [(27, L.LV_SETTLE_PICK_OFFER_SLOT, 13.0, 0.6), (30, L.LV_SETTLE_PICK_OFFER_SLOT, 7.0, 0.4)], # 5: CardSettlement
            [(0, L.LV_END_DUR_DONE_SLOT, 5.0, 0.45), (44, 4, 6.0, 0.55), (14, 42, 9.0, 0.60)],           # 6: PostCombatBoard
            # 7: CombatSpells — Done(75@0) + disp(5@14) + Normalize(98@20) + Firestorm..Whirlwind(99..102) + Doom(103@60)
            [(0, L.LV_END_DUR_DONE_SLOT, 3.0, 0.45), (14, 5, 3.0, 0.50),
             (20, L.LV_TERRAIN_NORMALIZE_SLOT, 3.0, 0.55),
             (21, L.LV_TERRAIN_PLACE_BASE + 0, 2.0, 0.58),
             (22, L.LV_TERRAIN_PLACE_BASE + 1, 2.0, 0.52),
             (23, L.LV_TERRAIN_PLACE_BASE + 2, 2.0, 0.56),
             (24, L.LV_TERRAIN_PLACE_BASE + 3, 2.0, 0.54),
             (60, L.LV_IMPENDING_DOOM_SLOT, 3.0, 0.68)],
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
        ds = L.ArbT2Set(recs, kids, rids, bank, "cpu", lv_slots=L.LV_SLOTS_SPELLS_K104)

        # Stage 7 alone: all 8 kids across 8 distinct cells compete in ONE joint softmax!
        idx_cs = torch.tensor([7], dtype=torch.long)
        for p in t2.parameters():
            p.grad = None
        lp_cs, _, _, h_cs = L.losses_arb(t0, trunk, t2, ds, idx_cs, grad_trunk=False, per_record_norm=True)
        probs_cs = np.array([3, 3, 3, 2, 2, 2, 2, 3], dtype=np.float64) / 20.0
        exp_h_cs = float(-(probs_cs * np.log(probs_cs)).sum())
        self.assertAlmostEqual(float(h_cs.item()), exp_h_cs, places=5)
        self.assertGreater(float((lp_cs - h_cs).item()), 1e-6)
        lp_cs.backward()
        for sl in range(98, 104):
            self.assertGreater(float(t2.kid.weight.grad[sl].abs().max()), 1e-6, f"zero grad on k104 slot {sl}")
        self.assertGreater(float(t2.spell_gather.q_dur.weight.grad.abs().max()), 1e-6)
        self.assertGreater(float(t2.spell_gather.b_proj.weight.grad.abs().max()), 1e-6)

        # Full 8-stage batch with both 7-tuple (auto-padded to 8) and 8-tuple stage_weights
        idx_all = torch.arange(8, dtype=torch.long)
        for sw in ((1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 1.2), (1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 1.2, 1.5)):
            for p in list(t0.parameters()) + list(net1.parameters()) + list(t2.parameters()):
                p.grad = None
            lp_all, lv_all, ln_all, h_all = L.losses_arb(
                t0, trunk, t2, ds, idx_all, grad_trunk=True, per_record_norm=True, stage_weights=sw
            )
            self.assertGreater(float(h_all.item()), 0.5)
            (lp_all + lv_all + ln_all).backward()
            self.assertGreater(float(t0.in_proj.weight.grad[:, 16:20].abs().max()), 1e-6)
            self.assertGreater(float(net1.rdur_proj.weight.grad[:, 10:21].abs().max()), 1e-6)
            self.assertGreater(float(t2.rdur_to_inp.weight.grad[:, 10:21].abs().max()), 1e-6)
            self.assertGreater(float(t2.ndur_to_inp.weight.grad[:, 10:21].abs().max()), 1e-6)
            fl8_off = 24 + t2.t2_planes - 2
            self.assertGreater(float(t2.inp[0].weight.grad[:, fl8_off : fl8_off + 2].abs().max()), 1e-6)

    def test_full46_compact_onnx_ort_parity_and_trt_uint8_rule(self):
        """Verify Full-46 (s50/k104/d20/dur21/flags8) compact ONNX + tier2_energy.onnx + reexport_arb24_fast
        roundtrip parity (< 1e-5 FP32, < 3e-3 ORT FP16) across ALL 104 slots & ZERO TRT-10 UINT8 violations."""
        torch.manual_seed(4602)
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            t0 = L.RosterT0Net(d_unit=L.D_UNIT_SPELLS_FULL)
            net1 = L.PosNetArb(
                32, 1, d_unit=L.D_UNIT_SPELLS_FULL, n_global_scalars=L.N_GLOBAL_SCALARS_S50,
                per_side_necro=True, dur_feat_dim=L.DUR_FEAT_DIM_FULL,
            )
            trunk = L.TrunkArb(net1)
            t2 = L.T2NetArb(
                32, 24, 1, lview=True, energy_arch="conv3x3_pool", vhead_res=True, kid_move_gather=True,
                d_unit=L.D_UNIT_SPELLS_FULL, n_global_scalars=L.N_GLOBAL_SCALARS_S50, per_side_necro=True,
                lv_slots=L.LV_SLOTS_SPELLS_K104, dur_feat_dim=L.DUR_FEAT_DIM_FULL, flags_dim=L.FLAGS_DIM_FULL,
            )
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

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
        t0.eval()
        net1.eval()
        trunk.eval()
        t2.eval()

        with tempfile.TemporaryDirectory() as td:
            torch.save(t0.state_dict(), os.path.join(td, "t0.pt"))
            torch.save(net1.state_dict(), os.path.join(td, "net.pt"))
            torch.save(t2.state_dict(), os.path.join(td, "t2.pt"))
            L.export_onnx_arb(t0, trunk, t2, td, dev="cpu", folded=True, compact=True, split_ehead=True)
            with open(os.path.join(td, "lattice.json")) as f:
                lat = json.load(f)
            self.assertEqual(lat["d_unit"], 20)
            self.assertEqual(lat["d_unit_pad"], 24)
            self.assertEqual(lat["lv_slots"], 104)
            self.assertEqual(lat["dur_feat_dim"], 21)
            self.assertEqual(lat["flags_dim"], 8)
            self.assertEqual(lat["ut0_pack_dim"], 75 * 24 + 1392)
            with open(os.path.join(td, "meta.json"), "w") as f:
                json.dump({
                    "arb_roster": True, "t1_arch": "pos:32x1", "arch": "24x1", "norm": "bn",
                    "gpool": True, "gpool_se": True, "energy_arch": "conv3x3_pool",
                    "vhead_res": True, "kid_move_gather": True, "d_unit": 20, "d_unit_pad": 24,
                    "n_global_scalars": 50, "lv_slots": 104, "dur_feat_dim": 21, "flags_dim": 8,
                    "per_side_necro": True, "adv_necro_sel": True, "spells_enabled": True,
                }, f)

            # Verify reexport_arb24_fast.load_arb24_models roundtrips Full-46 without crashing (Carbon #1618 M8)!
            t0_l, tr_l, t2_l, _, _, cfg_l = REX.load_arb24_models(td, dev="cpu")
            self.assertTrue(cfg_l["spells_enabled"])
            self.assertEqual(cfg_l["lv_slots"], 104)
            self.assertEqual(cfg_l["d_unit"], 20)
            self.assertEqual(cfg_l["dur_feat_dim"], 21)
            self.assertEqual(cfg_l["flags_dim"], 8)

            # Verify 0 TRT-10 UINT8 violations across all 4 ONNX graphs + full parity across all 104 slots!
            for fn in ("t0.onnx", "tier1.onnx", "tier2.onnx", "tier2_energy.onnx"):
                REX.assert_onnx_no_uint8_shape_ops(os.path.join(td, fn))
            res = REX.verify_folded_parity(t0_l, tr_l, t2_l, td, batch=4, seed=20261211, pt_tol=1e-5)
            for k, v in res["pt"].items():
                self.assertLess(v, 1e-5, f"Full-46 folded FP32 parity failed on {k}: {v}")

    def test_full46_lossless_surgery_from_s36_and_s50_k98_and_cli_8stage(self):
        """Verify one-time lossless checkpoint surgery into Full-46 (s50/k104/d20/dur21/flags8) from BOTH:
          (A) s36/k73/d15/flags6 -> Full-46 (FP64 < 1e-12, 0 UINT8 violations, warm opt.pt)
          (B) trained s50/k98/d16/dur10/flags6 -> Full-46 (FP64 < 1e-12, 0 UINT8 violations, warm opt.pt)
        plus a real CLI learner run on 8-stage (0..=7) v2 data verifying stage 7 ('cs') holdout metrics."""
        with tempfile.TemporaryDirectory() as td:
            src_s36 = os.path.join(td, "src_s36")
            dst_f46_from_s36 = os.path.join(td, "dst_full46_from_s36")
            src_w1 = os.path.join(td, "src_w1_k98")
            dst_f46_from_w1 = os.path.join(td, "dst_full46_from_w1")
            data_dir = os.path.join(td, "data_v2_8stage")
            out_dir = os.path.join(td, "gen_full46")
            os.makedirs(src_s36)
            os.makedirs(src_w1)

            saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
            try:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
                # (A) Build s36/k73/d15 checkpoint + opt.pt
                torch.manual_seed(66)
                t0_a = L.RosterT0Net(d_unit=15)
                n1_a = L.PosNetArb(32, 1, d_unit=15, n_global_scalars=36, per_side_necro=True)
                tr_a = L.TrunkArb(n1_a)
                t2_a = L.T2NetArb(
                    32, 24, 1, lview=True, energy_arch="conv3x3_pool", vhead_res=True, kid_move_gather=True,
                    d_unit=15, n_global_scalars=36, per_side_necro=True, lv_slots=73,
                )
                named_a = (
                    [(f"t0.{n}", p) for n, p in t0_a.named_parameters()]
                    + [(f"t2.{n}", p) for n, p in t2_a.named_parameters()]
                    + [(f"net1.{n}", p) for n, p in n1_a.named_parameters()]
                )
                gr_a, gn_a, gs_a, _ = L._build_opt_groups([("main", named_a, 1.5e-4)], 1e-4, True)
                opt_a = torch.optim.AdamW(gr_a, lr=1.5e-4, weight_decay=1e-4)
                for _, p in named_a:
                    p.grad = torch.randn_like(p) * 0.01
                opt_a.step()
                comp_a = L._opt_compat_dict(
                    gn_a, gs_a, 1.5e-4, 1e-4, True, True, [1.0, 1.0, 1.0], False, False,
                    L._bn_stats_crc(n1_a, t2_a, t0_a),
                )
                torch.save(t0_a.state_dict(), os.path.join(src_s36, "t0.pt"))
                torch.save(n1_a.state_dict(), os.path.join(src_s36, "net.pt"))
                torch.save(t2_a.state_dict(), os.path.join(src_s36, "t2.pt"))
                torch.save({"compat": comp_a, "state_dict": opt_a.state_dict()}, os.path.join(src_s36, "opt.pt"))
                L.export_onnx_arb(t0_a, tr_a, t2_a, src_s36, dev="cpu", folded=True, compact=True, split_ehead=True)
                with open(os.path.join(src_s36, "meta.json"), "w") as f:
                    json.dump({
                        "arb_roster": True, "t1_arch": "pos:32x1", "arch": "24x1", "norm": "bn",
                        "gpool": True, "gpool_se": True, "energy_arch": "conv3x3_pool",
                        "vhead_res": True, "kid_move_gather": True, "d_unit": 15,
                        "n_global_scalars": 36, "lv_slots": 73, "per_side_necro": True, "adv_necro_sel": True,
                    }, f)

                # (B) Build trained s50/k98/d16/dur10/flags6 checkpoint (non-zero spell/dur weights!) + opt.pt
                t0_b, n1_b, tr_b, t2_b = _make_random_s50_models(
                    c1=32, b1=1, c2=24, b2=1, seed=77, init_spell_receivers=True
                )
                named_b = (
                    [(f"t0.{n}", p) for n, p in t0_b.named_parameters()]
                    + [(f"t2.{n}", p) for n, p in t2_b.named_parameters()]
                    + [(f"net1.{n}", p) for n, p in n1_b.named_parameters()]
                )
                gr_b, gn_b, gs_b, _ = L._build_opt_groups([("main", named_b, 1.5e-4)], 1e-4, True)
                opt_b = torch.optim.AdamW(gr_b, lr=1.5e-4, weight_decay=1e-4)
                for _, p in named_b:
                    p.grad = torch.randn_like(p) * 0.01
                opt_b.step()
                comp_b = L._opt_compat_dict(
                    gn_b, gs_b, 1.5e-4, 1e-4, True, True, [1.0, 1.0, 1.0], False, False,
                    L._bn_stats_crc(n1_b, t2_b, t0_b),
                )
                torch.save(t0_b.state_dict(), os.path.join(src_w1, "t0.pt"))
                torch.save(n1_b.state_dict(), os.path.join(src_w1, "net.pt"))
                torch.save(t2_b.state_dict(), os.path.join(src_w1, "t2.pt"))
                torch.save({"compat": comp_b, "state_dict": opt_b.state_dict()}, os.path.join(src_w1, "opt.pt"))
                L.export_onnx_arb(t0_b, tr_b, t2_b, src_w1, dev="cpu", folded=True, compact=True, split_ehead=True)
                with open(os.path.join(src_w1, "meta.json"), "w") as f:
                    json.dump({
                        "arb_roster": True, "t1_arch": "pos:32x1", "arch": "24x1", "norm": "bn",
                        "gpool": True, "gpool_se": True, "energy_arch": "conv3x3_pool",
                        "vhead_res": True, "kid_move_gather": True, "d_unit": 16,
                        "n_global_scalars": 50, "lv_slots": 98, "per_side_necro": True,
                        "adv_necro_sel": True, "spells_enabled": True,
                    }, f)
            finally:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

            # Surgery (A): s36/k73/d15 -> Full-46 s50/k104/d20/dur21/flags8
            res_a = US.upgrade_dir(src_s36, dst_f46_from_s36, verify=True, seed=20261211, full46=True)
            self.assertEqual(len(res_a["widened_params"]), 7)
            self.assertTrue(res_a["target_schema"]["full46"])
            self.assertTrue(res_a["verify"]["opt"]["warm_loaded"])
            for k, v in res_a["verify"]["fp64"].items():
                self.assertLess(v, 1e-12, f"s36->Full46 FP64 diff on {k}: {v}")
            for k, v in res_a["verify"]["fp32"].items():
                self.assertLess(v, 1e-6, f"s36->Full46 FP32 diff on {k}: {v}")

            # Surgery (B): trained s50/k98/d16/dur10/flags6 -> Full-46 s50/k104/d20/dur21/flags8 (auto full46!)
            res_b = US.upgrade_dir(src_w1, dst_f46_from_w1, verify=True, seed=20261211)
            self.assertEqual(len(res_b["widened_params"]), 10)  # 7 base + 3 dur10->dur21
            self.assertEqual(len(res_b["new_spell_keys"]), 0)
            self.assertTrue(res_b["target_schema"]["full46"])
            self.assertTrue(res_b["verify"]["opt"]["warm_loaded"])
            for k, v in res_b["verify"]["fp64"].items():
                self.assertLess(v, 1e-12, f"s50/k98->Full46 FP64 diff on {k}: {v}")
            for k, v in res_b["verify"]["fp32"].items():
                self.assertLess(v, 1e-6, f"s50/k98->Full46 FP32 diff on {k}: {v}")

            # Build synthetic 8-stage (0..=7) v2 training data and run CLI learner warm-started from dst_f46_from_s36!
            _make_synth_v2_dir(data_dir, seed=99, n_t1=16, n_t2=32, n_e_groups=8)
            # Append stage 6 & stage 7 records with k104 spatial slots 98..103 into chunk_0001
            rosters_f = np.array([L.make_classic_mlrs_entry(necro_p0="terrain", necro_p1="mana")], dtype=L.MLRS_V2_DTYPE)
            r_extra = np.zeros(8, dtype=L.MLA2_DTYPE_S50)
            kids_extra = []
            for i in range(8):
                st = 7 if (i % 4 in (0, 1)) else 6
                r_extra[i]["stage"] = st
                r_extra[i]["sink"] = 1
                r_extra[i]["n"] = 20.0
                r_extra[i]["q"] = 0.55
                r_extra[i]["rboard"][0] = 1
                r_extra[i]["rboard"][SL.CELLS - 1] = 27
                r_extra[i]["nflags"][10] = L.NFLAG_ENEMY_DISPLACED_FROM
                r_extra[i]["nflags"][11] = L.NFLAG_ENEMY_DISPLACED_TO
                r_extra[i]["rspell"][0, [13, 14, 15]] = 1
                r_extra[i]["nspell"] = r_extra[i]["rspell"]
                r_extra[i]["rdur"][5] = [0x63, 2, 0x47, 1]
                r_extra[i]["ndur"][8] = [0x11, 1, 0x80 | 0x2B, 0]
                ks = (
                    [(0, 75, 8.0, 0.5), (14, 42, 12.0, 0.6)]
                    if st == 6
                    else [(0, 75, 5.0, 0.45), (20, 98, 7.0, 0.6), (30, 103, 8.0, 0.65)]
                )
                r_extra[i]["kids"] = len(ks)
                for c, sl, kn, kq in ks:
                    k = np.zeros(1, dtype=L.KID_DTYPE)[0]
                    k["cell"] = c
                    k["slot"] = sl
                    k["n"] = kn
                    k["q"] = kq
                    kids_extra.append(k)
            L.write_mla2(os.path.join(data_dir, "t2", "chunk_0001.bin"), r_extra, np.array(kids_extra, dtype=L.KID_DTYPE))
            L.write_mlrs(os.path.join(data_dir, "t2", "chunk_0001.rosters"), rosters_f)

            cmd = [
                sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "minions_lattice_learner.py"),
                "--arb-roster", "--spells-enabled",
                "--data", data_dir,
                "--t0", os.path.join(dst_f46_from_s36, "t0.pt"),
                "--t1", os.path.join(dst_f46_from_s36, "net.pt"),
                "--init", os.path.join(dst_f46_from_s36, "t2.pt"),
                "--opt-init", os.path.join(dst_f46_from_s36, "opt.pt"),
                "--t1-arch", "pos:32x1", "--arch", "24x1",
                "--norm", "bn", "--gpool", "--gpool-se", "--vhead-res", "--kid-move-gather",
                "--energy-arch", "conv3x3_pool", "--energy-target", "pairwise_ver",
                "--t2-per-record-norm", "--adam-no-decay-1d",
                "--t2-stage-weights", "1,1,1,1,1,1,1.2,1.5",
                "--lr", "1.5e-4", "--wd", "1e-4",
                "--epochs", "1", "--batch", "8", "--t1-batch", "8", "--energy-batch", "4",
                "--bn-recal", "2", "--energy-bn-recal", "2", "--holdout-every", "4",
                "--no-hash-holdout", "--energy-min-group-visits", "0",
                "--out", out_dir,
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["MINIONS_N"] = str(SL.N)
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"Full-46 CLI learner failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            with open(os.path.join(out_dir, "meta.json")) as f:
                meta = json.load(f)
            with open(os.path.join(out_dir, "lattice.json")) as f:
                lat = json.load(f)
            self.assertTrue(meta.get("opt_warm_loaded"), f"Expected opt_warm_loaded=True, stdout:\n{proc.stdout}")
            self.assertTrue(meta.get("spells_enabled") and lat.get("spells_enabled"))
            self.assertEqual(lat.get("lv_slots"), 104)
            self.assertEqual(lat.get("n_global_scalars"), 50)
            self.assertEqual(lat.get("d_unit"), 20)
            self.assertEqual(lat.get("d_unit_pad"), 24)
            self.assertEqual(lat.get("dur_feat_dim"), 21)
            self.assertEqual(lat.get("flags_dim"), 8)
            self.assertEqual(lat.get("ut0_pack_dim"), 75 * 24 + 1392)
            self.assertIn("cs_t2_n", proc.stdout, f"Expected stage-7 'cs' holdout metrics in stdout:\n{proc.stdout}")
            for fn in ("t0.onnx", "tier1.onnx", "tier2.onnx", "tier2_energy.onnx"):
                REX.assert_onnx_no_uint8_shape_ops(os.path.join(out_dir, fn))

    def test_backward_compat_s36_k73_load_export_and_parity(self):
        """Regression guard: verify live board10 s36/k73/d15/flags6 checkpoints still load,
        export (d_unit_pad=16, ut0_pack_dim=75*ch+1200), and pass compact ORT parity untouched."""
        with tempfile.TemporaryDirectory() as td:
            saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
            try:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
                torch.manual_seed(3673)
                t0 = L.RosterT0Net(d_unit=15)
                n1 = L.PosNetArb(32, 1, d_unit=15, n_global_scalars=36, per_side_necro=True)
                tr = L.TrunkArb(n1)
                t2 = L.T2NetArb(
                    32, 24, 1, lview=True, energy_arch="conv3x3_pool", vhead_res=True, kid_move_gather=True,
                    d_unit=15, n_global_scalars=36, per_side_necro=True, lv_slots=73,
                )
                torch.save(t0.state_dict(), os.path.join(td, "t0.pt"))
                torch.save(n1.state_dict(), os.path.join(td, "net.pt"))
                torch.save(t2.state_dict(), os.path.join(td, "t2.pt"))
                L.export_onnx_arb(t0, tr, t2, td, dev="cpu", folded=True, compact=True, split_ehead=True)
                with open(os.path.join(td, "meta.json"), "w") as f:
                    json.dump({
                        "arb_roster": True, "t1_arch": "pos:32x1", "arch": "24x1", "norm": "bn",
                        "gpool": True, "gpool_se": True, "energy_arch": "conv3x3_pool",
                        "vhead_res": True, "kid_move_gather": True, "d_unit": 15,
                        "n_global_scalars": 36, "lv_slots": 73, "per_side_necro": True, "adv_necro_sel": True,
                    }, f)
            finally:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

            with open(os.path.join(td, "lattice.json")) as f:
                lat = json.load(f)
            self.assertEqual(lat["d_unit"], 15)
            self.assertEqual(lat["d_unit_pad"], 16)
            self.assertEqual(lat["lv_slots"], 73)
            self.assertEqual(lat["ut0_pack_dim"], 75 * 24 + 1200)
            self.assertNotIn("spells_enabled", lat)

            t0_l, tr_l, t2_l, _, _, cfg_l = REX.load_arb24_models(td, dev="cpu")
            self.assertFalse(cfg_l["spells_enabled"])
            self.assertEqual(cfg_l["flags_dim"], 6)
            self.assertEqual(cfg_l["lv_slots"], 73)
            res = REX.verify_folded_parity(t0_l, tr_l, t2_l, td, batch=4, seed=20261211, pt_tol=1e-5)
            for k, v in res["pt"].items():
                self.assertLess(v, 1e-5, f"s36/k73 folded FP32 parity failed on {k}: {v}")


if __name__ == "__main__":
    unittest.main()
