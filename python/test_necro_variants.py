#!/usr/bin/env python3
"""Comprehensive CPU-only test suite for Necromancer Variants (`N_GLOBAL_SCALARS: 18 -> 22`,
per-side `rnecro: [B, 2, d_unit]`, `MLRS` v2 `220B`, holdout CRC stability, mixed `s18`/`s22` replay,
V3b folded ONNX algebra, `--t1-int8` calibration, and lossless `upgrade_necro_scalars.py` surgery).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""` forced before importing torch/onnxruntime).
"""

import hashlib
import json
import os
import sys
import tempfile
import unittest
import zlib

# Strictly CPU-only: never touch live GPU training.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MINIONS_N", "10")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

import minions_lattice_learner as L  # noqa: E402
import minions_steps_learner as SL  # noqa: E402
import reexport_arb24_fast as R  # noqa: E402
import upgrade_necro_scalars as UN  # noqa: E402
import upgrade_necro_sel as UNS  # noqa: E402


def _make_random_slots(rng, k=6):
    slots = np.zeros(L.MAX_ROSTER_SLOTS, dtype=L.UNIT_DEF_DTYPE)
    chosen = rng.choice(L.MAX_ROSTER_SLOTS, size=k, replace=False)
    av0 = 1 << 1
    av1 = 1 << 1
    for idx, s in enumerate(chosen):
        is_uns = bool(rng.random() < 0.2)
        atk = 0 if is_uns else int(rng.integers(1, 10))
        dfn = int(rng.integers(1, 10))
        spd = int(rng.integers(1, 4))
        rn = int(rng.integers(1, 4))
        cost = int(rng.integers(2, 9))
        reb = int(rng.integers(0, cost))
        fl = L.UNIT_FLAG_OCCUPIED | (L.UNIT_FLAG_UNSUMMON if is_uns else 0)
        if rng.random() < 0.3:
            fl |= L.UNIT_FLAG_FLYING
        if rng.random() < 0.3:
            fl |= L.UNIT_FLAG_PERSISTENT
        slots[s] = (atk, dfn, spd, rn, cost, reb, fl, 0)
        if idx < 2 or rng.random() < 0.7:
            av0 |= 1 << (2 + int(s))
        if idx >= k - 2 or rng.random() < 0.7:
            av1 |= 1 << (2 + int(s))
    return slots, np.array([av0, av1], dtype="<u4")


def _make_dir_versioned(out_dir, version_s22, seed=0, n_rosters=3, n_t1=16, n_t2=16, n_e=4):
    """Write a complete synthetic chunk dir in EITHER legacy `(MLRS v1, s18)` OR new `(MLRS v2, s22)` format."""
    rng = np.random.default_rng(seed)
    necro_pairs = [("basic", "basic"), ("deadly", "flurry"), ("zombie", "ranged"), ("mounted", "arcane")]

    if version_s22:
        rosters = np.zeros(n_rosters, dtype=L.MLRS_V2_DTYPE)
        for i in range(n_rosters):
            slots, av = _make_random_slots(rng)
            rosters[i]["slots"] = slots
            rosters[i]["avail"] = av
            p0, p1 = necro_pairs[i % len(necro_pairs)]
            L.set_mlrs_necros(rosters[i], p0, p1)
        msta_dt, mla2_dt, mlae_dt = L.MSTA_DTYPE, L.MLA2_DTYPE, L.MLAE_DTYPE
        ns = L.N_GLOBAL_SCALARS
    else:
        rosters = np.zeros(n_rosters, dtype=L.MLRS_V1_DTYPE)
        for i in range(n_rosters):
            slots, av = _make_random_slots(rng)
            rosters[i]["slots"] = slots
            rosters[i]["avail"] = av
        msta_dt, mla2_dt, mlae_dt = L.MSTA_DTYPE_S18, L.MLA2_DTYPE_S18, L.MLAE_DTYPE_S18
        ns = L.N_GLOBAL_SCALARS_S18

    def _necro_sc_for(ridx, side):
        if not version_s22:
            return None
        e = rosters[ridx]["necro_econ"]
        me, opp = int(side), int(side) ^ 1
        return np.array(
            [e[me, 0] / 3.0, e[opp, 0] / 3.0, float(e[me, 1]), float(e[opp, 1])],
            dtype=np.float32,
        )

    t1 = np.zeros(n_t1, dtype=msta_dt)
    for i in range(n_t1):
        ri = i % n_rosters
        sd = i & 1
        t1[i]["roster_idx"] = ri
        t1[i]["side"] = sd
        t1[i]["stage"] = 0
        t1[i]["visits"] = 100
        t1[i]["turn"] = i % 15
        t1[i]["outcome"] = 1 | (2 << 2)
        t1[i]["target"] = float(rng.uniform(0.1, 0.9))
        t1[i]["prior"] = float(rng.uniform(0.1, 0.9))
        sc = rng.uniform(0.0, 0.8, size=ns).astype(np.float32)
        sc[9:12] = 0.0
        if version_s22:
            sc[18:22] = _necro_sc_for(ri, sd)
        t1[i]["rscal"] = sc
        t1[i]["rboard"][0] = 1
        t1[i]["rboard"][99] = 27
        t1[i]["rboard"][12] = 2
        t1[i]["rterr"][4] = 1
        t1[i]["rreinf"][0, 0] = 1
    L.write_msta(os.path.join(out_dir, "t1", "chunk_0000.bin"), t1)
    L.write_mlrs(os.path.join(out_dir, "t1", "chunk_0000.rosters"), rosters)

    t2 = np.zeros(n_t2, dtype=mla2_dt)
    kids = []
    for i in range(n_t2):
        ri = i % n_rosters
        sd = i & 1
        t2[i]["roster_idx"] = ri
        t2[i]["side"] = sd
        t2[i]["stage"] = i % 3
        t2[i]["sink"] = 1
        t2[i]["turn"] = i % 15
        t2[i]["n"] = 50.0
        t2[i]["q"] = float(rng.uniform(0.1, 0.9))
        sc = rng.uniform(0.0, 0.8, size=ns).astype(np.float32)
        sc[9:12] = 0.0
        nsc = rng.uniform(0.0, 0.8, size=ns).astype(np.float32)
        if version_s22:
            n_tail = _necro_sc_for(ri, sd)
            sc[18:22] = n_tail
            nsc[18:22] = n_tail
        t2[i]["rscal"] = sc
        t2[i]["nscal"] = nsc
        t2[i]["rboard"][0] = 1
        t2[i]["rboard"][99] = 27
        t2[i]["nfinal"][0] = 1
        t2[i]["nflags"][0] = L.NFLAG_DECIDED
        t2[i]["kids"] = 3
        for sl in (0, 3, 41):
            kids.append((0, sl, 0, 10.0, 0.5))
    L.write_mla2(os.path.join(out_dir, "t2", "chunk_0000.bin"), t2, np.array(kids, dtype=L.KID_DTYPE))
    L.write_mlrs(os.path.join(out_dir, "t2", "chunk_0000.rosters"), rosters)

    erows = []
    for g in range(n_e):
        ri = g % n_rosters
        sd = g & 1
        root = np.zeros(1, dtype=mlae_dt)[0]
        root["kind"] = 0
        root["side"] = sd
        root["roster_idx"] = ri
        root["visits"] = 20.0
        root["q"] = 0.5
        root["sv"] = 0.5
        root["prior"] = 0.5
        sc = rng.uniform(0.0, 0.8, size=ns).astype(np.float32)
        sc[9:12] = 0.0
        if version_s22:
            sc[18:22] = _necro_sc_for(ri, sd)
        root["scal"] = sc
        root["c0"][0] = 1
        root["c0"][99] = 27
        erows.append(root)
        for c_i in range(3):
            ch = np.zeros(1, dtype=mlae_dt)[0]
            ch["kind"] = 1
            ch["side"] = sd
            ch["roster_idx"] = ri
            ch["visits"] = float(1 + c_i * 5)
            ch["q"] = 0.4 + 0.1 * c_i
            ch["sv"] = 0.5
            ch["prior"] = 0.3
            ch["scal"] = sc
            ch["c0"][0] = 1
            ch["c1"][0] = L.NFLAG_STAY if c_i == 0 else L.NFLAG_DECIDED
            erows.append(ch)
    L.write_mlae(os.path.join(out_dir, "t1e", "chunk_0000.bin"), np.array(erows, dtype=mlae_dt))
    L.write_mlrs(os.path.join(out_dir, "t1e", "chunk_0000.rosters"), rosters)
    return rosters, t1, t2


class TestNecroVariants(unittest.TestCase):
    def test_necro_stat_vecs_and_wire_constants(self):
        # Wire sizes at N=10
        self.assertEqual(SL.N, 10)
        self.assertEqual(L.N_GLOBAL_SCALARS_S18, 18)
        self.assertEqual(L.N_GLOBAL_SCALARS, 22)
        self.assertEqual(L.ARB_POS_SCALARS_S18, 15)
        self.assertEqual(L.ARB_POS_SCALARS, 19)
        self.assertEqual(L.MLRS_V1_REC_BYTES, 200)
        self.assertEqual(L.MLRS_V2_REC_BYTES, 220)
        self.assertEqual(L.MLRS_V2_DTYPE.fields["avail"][1], 0)
        self.assertEqual(L.MLRS_V2_DTYPE.fields["slots"][1], 8)
        self.assertEqual(L.MLRS_V2_DTYPE.fields["necros"][1], 200)
        self.assertEqual(L.MLRS_V2_DTYPE.fields["necro_econ"][1], 216)
        self.assertEqual((L.MSTA_REC_BYTES_S18, L.MSTA_REC_BYTES), (340, 356))
        self.assertEqual((L.MLA2_REC_BYTES_S18, L.MLA2_REC_BYTES), (660, 692))
        self.assertEqual((L.MLAE_REC_BYTES_S18, L.MLAE_REC_BYTES), (340, 356))

        # Tie invariant: per_side_necro == (n_global_scalars == 22)
        self.assertEqual(L.resolve_arb_scalar_cfg(18), (18, False))
        self.assertEqual(L.resolve_arb_scalar_cfg(22), (22, True))
        with self.assertRaises(ValueError):
            L.resolve_arb_scalar_cfg(18, True)
        with self.assertRaises(ValueError):
            L.resolve_arb_scalar_cfg(22, False)
        with self.assertRaises(ValueError):
            L.resolve_arb_scalar_cfg(20)

        # Verify all 7 canonical Necromancer UnitDef -> stat_vec encodings match Rust UnitDef::to_stat_vec()
        self.assertEqual(set(L.NECRO_SPECS.keys()), {"basic", "arcane", "zombie", "deadly", "ranged", "flurry", "mounted"})
        vecs = {}
        for name, (udef, inc, ez) in L.NECRO_SPECS.items():
            v = L.unit_defs_to_stat_vecs(np.array([udef], dtype=L.UNIT_DEF_DTYPE))[0]
            vecs[name] = (v, inc, ez)
            self.assertEqual(v[0], 1.0)  # occupied
            self.assertEqual(v[1], 1.0)  # is_necro
            self.assertEqual(v[7], 0.0)  # cost=0
            self.assertEqual(v[8], 0.0)  # rebate=0
            self.assertEqual(v[11], 1.0)  # persistent
            self.assertEqual(v[12], 1.0)  # spawn
            self.assertEqual(v[14], 0.0)  # !blink

        np.testing.assert_allclose(vecs["basic"][0], np.array(L.NECRO_STAT_VEC, dtype=np.float32), atol=0.0, rtol=0.0)
        self.assertEqual((vecs["basic"][1], vecs["basic"][2]), (3, 0))
        self.assertAlmostEqual(float(vecs["arcane"][0][4]), 1.0)
        self.assertEqual((vecs["arcane"][1], vecs["arcane"][2]), (3, 0))
        self.assertAlmostEqual(float(vecs["zombie"][0][4]), 1.0)
        self.assertEqual(float(vecs["zombie"][0][9]), 0.0)  # !lumbering
        self.assertEqual((vecs["zombie"][1], vecs["zombie"][2]), (2, 1))
        self.assertAlmostEqual(float(vecs["deadly"][0][2]), 1.0)  # atk=10/10
        self.assertEqual(float(vecs["deadly"][0][3]), 0.0)  # NOT unsummon
        self.assertAlmostEqual(float(vecs["deadly"][0][4]), 1.5)  # def=15/10
        self.assertAlmostEqual(float(vecs["ranged"][0][6]), 2.0 / 3.0)  # rng=2/3
        self.assertEqual(float(vecs["flurry"][0][2]), 0.0)  # unsummon -> atk_dmg=0
        self.assertEqual(float(vecs["flurry"][0][3]), 3.0)  # *** -> 3 stars
        self.assertEqual(float(vecs["flurry"][0][10]), 1.0)  # flying
        self.assertEqual(float(vecs["flurry"][0][13]), 1.0)  # flurry
        self.assertAlmostEqual(float(vecs["mounted"][0][5]), 2.0 / 3.0)  # spd=2/3
        self.assertEqual(float(vecs["mounted"][0][9]), 1.0)  # lumbering

    def test_roster_bank_dedup_and_side_orientation(self):
        # Identical 24-slot rosters with different Necros MUST NOT collapse in RosterBank (N7)
        e_basic = L.make_classic_mlrs_entry(necro_p0="basic", necro_p1="basic")
        e_deadly_basic = L.make_classic_mlrs_entry(necro_p0="deadly", necro_p1="basic")
        e_basic_deadly = L.make_classic_mlrs_entry(necro_p0="basic", necro_p1="deadly")
        e_flurry_mounted = L.make_classic_mlrs_entry(necro_p0="flurry", necro_p1="mounted")

        bank = L.RosterBank()
        pids = bank.add_mlrs_array(np.array([e_basic, e_deadly_basic, e_basic_deadly, e_flurry_mounted], dtype=L.MLRS_V2_DTYPE))
        self.assertEqual(len(bank), 8)  # 4 distinct 220B entries x 2 sides = 8 unique oriented IDs
        self.assertEqual(len(set(pids.ravel().tolist())), 8)

        # MLRS v1 (200B) with the exact same classic slots MUST deduplicate to e_basic's exact IDs!
        e_v1 = np.zeros(1, dtype=L.MLRS_V1_DTYPE)
        e_v1["avail"] = e_basic["avail"]
        e_v1["slots"] = e_basic["slots"]
        pids_v1 = bank.add_mlrs_array(e_v1)
        np.testing.assert_array_equal(pids_v1[0], pids[0])
        self.assertEqual(len(bank), 8)

        # Verify side=0 vs side=1 swaps [necro_me, necro_opp] accurately
        necro_np = bank.necro_numpy()
        fm_s0 = necro_np[pids[3, 0]]  # P0=flurry, P1=mounted
        fm_s1 = necro_np[pids[3, 1]]  # P1=mounted, P0=flurry
        np.testing.assert_array_equal(fm_s0[0], fm_s1[1])
        np.testing.assert_array_equal(fm_s0[1], fm_s1[0])
        self.assertEqual(float(fm_s0[0, 3]), 3.0)   # flurry ***
        self.assertEqual(float(fm_s0[1, 9]), 1.0)   # mounted lumbering

        # Reject corrupted MLRS header (version=1 with rec_bytes=220)
        with tempfile.TemporaryDirectory() as td:
            bad_p = os.path.join(td, "bad.rosters")
            with open(bad_p, "wb") as f:
                f.write(L.MLRS_MAGIC + np.array([1, 0, 220], dtype="<u4").tobytes())
            with self.assertRaises(ValueError):
                L.read_mlrs(bad_p)

    def test_holdout_crc_zero_drift_legacy_s18_vs_s22(self):
        """N7: Legacy v1/s18 chunks padded to s22 MUST produce 100% identical train/holdout masks
        compared to the pre-necro s18 CRC formula (0% leakage), while non-basic necros hash b220."""
        rng = np.random.default_rng(4242)
        n_rosters = 8
        n_recs = 200
        rosters_v1 = np.zeros(n_rosters, dtype=L.MLRS_V1_DTYPE)
        for i in range(n_rosters):
            rosters_v1[i]["slots"], rosters_v1[i]["avail"] = _make_random_slots(rng)

        recs_s18 = np.zeros(n_recs, dtype=L.MSTA_DTYPE_S18)
        for i in range(n_recs):
            recs_s18[i]["roster_idx"] = i % n_rosters
            recs_s18[i]["side"] = i & 1
            recs_s18[i]["rscal"] = rng.uniform(0.0, 1.0, size=18).astype(np.float32)
            recs_s18[i]["rboard"] = rng.integers(0, 53, size=SL.CELLS, dtype=np.uint8)
            recs_s18[i]["rterr"] = rng.integers(0, 4, size=SL.CELLS, dtype=np.uint8)
            recs_s18[i]["rreinf"] = rng.integers(0, 3, size=(L.MAX_ROSTER_SLOTS, 2), dtype=np.uint8)

        # Compute exact pre-necro reference holdout mask directly from b200 + side and 18 scalars
        raw200 = np.ascontiguousarray(rosters_v1).view(np.uint8).reshape(n_rosters, 200)
        ref_mask = np.empty(n_recs, dtype=bool)
        for i in range(n_recs):
            ri = int(recs_s18[i]["roster_idx"])
            sd = int(recs_s18[i]["side"])
            c = zlib.crc32(raw200[ri].tobytes() + bytes((sd,))) & 0xFFFFFFFF
            c = zlib.crc32(recs_s18[i]["rboard"].tobytes(), c)
            c = zlib.crc32(recs_s18[i]["rterr"].tobytes(), c)
            c = zlib.crc32(recs_s18[i]["rreinf"].tobytes(), c)
            rs18 = np.where(recs_s18[i]["rscal"] == 0.0, np.float32(0.0), recs_s18[i]["rscal"]).astype("<f4")
            c = zlib.crc32(rs18.tobytes(), c)
            ref_mask[i] = (c % 7) == 0

        with tempfile.TemporaryDirectory() as td:
            d_v1 = os.path.join(td, "v1_s18")
            d_v2 = os.path.join(td, "v2_s22_basic")
            L.write_msta(os.path.join(d_v1, "t1", "chunk_0000.bin"), recs_s18)
            L.write_mlrs(os.path.join(d_v1, "t1", "chunk_0000.rosters"), rosters_v1)

            rosters_v2 = L.mlrs_v1_to_v2(rosters_v1)
            recs_s22 = np.zeros(n_recs, dtype=L.MSTA_DTYPE)
            for k in L.MSTA_DTYPE_S18.names:
                if k != "rscal":
                    recs_s22[k] = recs_s18[k]
            recs_s22["rscal"] = L.pad_necro_scalars(recs_s18["rscal"])
            L.write_msta(os.path.join(d_v2, "t1", "chunk_0000.bin"), recs_s22)
            L.write_mlrs(os.path.join(d_v2, "t1", "chunk_0000.rosters"), rosters_v2)

            b1 = L.RosterBank()
            r1_loaded, g1, _ = L.load_t1_arb([d_v1], b1, n_scalars=22)
            m1 = L.arb_board_state_holdout_mask(g1, r1_loaded["rboard"], r1_loaded["rterr"], r1_loaded["rreinf"], r1_loaded["rscal"], 7, b1.crc_numpy())

            b2 = L.RosterBank()
            r2_loaded, g2, _ = L.load_t1_arb([d_v2], b2, n_scalars=22)
            m2 = L.arb_board_state_holdout_mask(g2, r2_loaded["rboard"], r2_loaded["rterr"], r2_loaded["rreinf"], r2_loaded["rscal"], 7, b2.crc_numpy())

            np.testing.assert_array_equal(m1, ref_mask)
            np.testing.assert_array_equal(m2, ref_mask)

            # Non-basic necro MUST yield a different roster CRC than basic on the same 24 slots
            r_nb = rosters_v2[:1].copy()
            L.set_mlrs_necros(r_nb[0], "deadly", "basic")
            b_nb = L.RosterBank()
            p_b = b_nb.add_mlrs_array(rosters_v2[:1])
            p_nb = b_nb.add_mlrs_array(r_nb)
            crcs = b_nb.crc_numpy()
            self.assertNotEqual(int(crcs[p_b[0, 0]]), int(crcs[p_nb[0, 0]]))

    def test_mixed_replay_window_v1_s18_and_v2_s22_training(self):
        """Mixed window combining legacy `(MLRS v1, s18)` and new `(MLRS v2, s22)` chunks loads cleanly,
        pads s18 with `[1.0, 1.0, 0.0, 0.0]`, preserves s22 necro scalars/rnecro, and trains end-to-end."""
        with tempfile.TemporaryDirectory() as td:
            d_old = os.path.join(td, "gen_s18")
            d_new = os.path.join(td, "gen_s22")
            _make_dir_versioned(d_old, version_s22=False, seed=10, n_rosters=3, n_t1=12, n_t2=12, n_e=4)
            _make_dir_versioned(d_new, version_s22=True, seed=20, n_rosters=4, n_t1=16, n_t2=16, n_e=4)

            bank = L.RosterBank()
            r1, t1_rids, nf1 = L.load_t1_arb([d_old, d_new], bank)
            r2, kids, t2_rids = L.load_t2_arb([d_old, d_new], bank)
            es, _, _ = L.ArbESet.from_dirs([d_old, d_new], bank, "cpu")
            bank.to_device("cpu")

            self.assertEqual(nf1, 2)
            self.assertEqual(len(r1), 28)
            self.assertEqual(len(r2), 28)
            self.assertEqual(es.n, 8)
            self.assertEqual(r1["rscal"].shape, (28, 22))
            self.assertEqual(r2["rscal"].shape, (28, 22))
            self.assertEqual(r2["nscal"].shape, (28, 22))
            # Legacy s18 records (first 12) must have exact Basic Necro padding [1.0, 1.0, 0.0, 0.0]
            np.testing.assert_allclose(
                r1["rscal"][:12, 18:22],
                np.broadcast_to(np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32), (12, 4)),
                atol=0.0, rtol=0.0,
            )
            # New s22 records include Zombie/Deadly/Flurry/Ranged -> base_income=2/3 and extra_zombies=1 present
            self.assertTrue(np.any(np.isclose(r1["rscal"][12:, 18:20], 2.0 / 3.0)))
            self.assertTrue(np.any(r1["rscal"][12:, 20:22] == 1.0))

            # Joint 2-step gradient flow through all 3 nets + 4 new scalar columns!
            torch.manual_seed(77)
            t0 = L.RosterT0Net()
            n1 = L.PosNetArb(32, 2)
            tr = L.TrunkArb(n1)
            t2 = L.T2NetArb(32, 24, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True)
            opt = torch.optim.AdamW(list(t0.parameters()) + list(n1.parameters()) + list(t2.parameters()), lr=1e-3)

            ds = L.ArbT2Set(r2, kids, t2_rids, bank, "cpu")
            xs1 = L.ArbT1Set(r1, t1_rids, bank, "cpu")
            ys1 = torch.from_numpy(r1["target"].astype(np.float32))
            for _ in range(2):
                opt.zero_grad()
                lp, lv, ln, _ = L.losses_arb(t0, tr, t2, ds, torch.arange(ds.n), grad_trunk=True)
                rb, rt, rs, rr, rtbl, ctx, rn = xs1.batch_inputs(t0, torch.arange(xs1.n))
                h1, b28, rstat = tr.forward_trunk_with_base(rb, rt, rs, rr, rtbl, ctx, rnecro=rn)
                vn, _ = t2.forward_root_from_base(h1, b28, rstat, rs, rr, ctx)
                l1 = L.vloss(vn, ys1)
                le, _ = L.energy_loss_arb(t0, tr, t2, es, torch.arange(es.n), grad_trunk=True, detach_body=False)
                loss = lp + lv + ln + l1 + le
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                # New scalar columns MUST receive non-zero gradients!
                self.assertGreater(float(n1.stem[0].weight.grad[:, 47:51].abs().max()), 0.0)
                self.assertGreater(float(t2.inp[0].weight.grad[:, 32 + 71 : 32 + 75].abs().max()), 0.0)
                opt.step()

    def test_per_side_necro_board_planes_and_v3b_folded_onnx(self):
        """Verify per-side rnecro board plane expansion, exact V3b folded ONNX algebra (0 new inputs on tier2.onnx),
        dual-width s18 vs s22 reexport_arb24_fast (including --t1-int8 calibration with rnecro)."""
        d = L.D_UNIT
        t2 = L.T2NetArb(32, 24, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True).eval()
        rboard = torch.zeros(1, SL.CELLS, dtype=torch.int32)
        rterr = torch.zeros(1, SL.CELLS, dtype=torch.int32)
        nfinal = torch.zeros(1, SL.CELLS, dtype=torch.int32)
        nflags = torch.zeros(1, SL.CELLS, dtype=torch.int32)
        rtbl = torch.zeros(1, L.MAX_ROSTER_SLOTS, d)
        rboard[0, 3] = 1     # my necro at (0, 3)
        rboard[0, 96] = 27   # opp necro at (9, 6)
        nfinal[0, 4] = 1     # my necro moved to (0, 4)

        defs = np.array([L.NECRO_SPECS["deadly"][0], L.NECRO_SPECS["flurry"][0]], dtype=L.UNIT_DEF_DTYPE)
        rnecro = torch.from_numpy(L.unit_defs_to_stat_vecs(defs, d_unit=d)).unsqueeze(0)  # [1, 2, 15]

        planes = t2.expand_planes(rboard, rterr, rtbl, nfinal, nflags, rnecro=rnecro)
        # Cell (0, 3): my necro (deadly) in 0..15, zeros in 15..30
        torch.testing.assert_close(planes[0, 0:d, 0, 3], rnecro[0, 0])
        torch.testing.assert_close(planes[0, d : 2 * d, 0, 3], torch.zeros(d))
        # Cell (9, 6): zeros in 0..15, opp necro (flurry) in 15..30
        torch.testing.assert_close(planes[0, 0:d, 9, 6], torch.zeros(d))
        torch.testing.assert_close(planes[0, d : 2 * d, 9, 6], rnecro[0, 1])
        # Cell (0, 4): final friendly necro (deadly) in LV_FINAL_ARB..LV_FINAL_ARB+15
        torch.testing.assert_close(planes[0, L.LV_FINAL_ARB : L.LV_FINAL_ARB + d, 0, 4], rnecro[0, 0])

        # Verify BOTH s18 and s22 folded exports + reexport_arb24_fast parity + --t1-int8 calibration
        orig_norm, orig_gp, orig_se = SL.NORM, SL.GPOOL, SL.GPOOL_SE
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            for ns, psn in ((18, False), (22, True)):
                torch.manual_seed(500 + ns)
                t0 = L.RosterT0Net().eval()
                n1 = L.PosNetArb(128, 1, n_global_scalars=ns, per_side_necro=psn).eval()
                tr = L.TrunkArb(n1).eval()
                t2_m = L.T2NetArb(
                    128, 32, 1, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True,
                    n_global_scalars=ns, per_side_necro=psn,
                ).eval()
                with tempfile.TemporaryDirectory() as td:
                    ckpt = os.path.join(td, "ckpt")
                    out_fp16 = os.path.join(td, "reexp_fp16")
                    out_i8 = os.path.join(td, "reexp_i8")
                    data_d = os.path.join(td, "data")
                    os.makedirs(ckpt)
                    torch.save(t0.state_dict(), os.path.join(ckpt, "t0.pt"))
                    torch.save(n1.state_dict(), os.path.join(ckpt, "net.pt"))
                    torch.save(t2_m.state_dict(), os.path.join(ckpt, "t2.pt"))
                    with open(os.path.join(ckpt, "meta.json"), "w") as f:
                        json.dump({
                            "arb_roster": True, "t1_arch": "pos:128x1", "arch": "32x1",
                            "norm": "bn", "gpool": True, "gpool_se": True,
                            "energy_arch": "conv3x3_pool", "kid_move_gather": True, "t1_node": True,
                            "n_global_scalars": ns, "per_side_necro": psn,
                        }, f)

                    res = R.reexport_dir(ckpt, dst_dir=out_fp16, verify=True)
                    for k in ("t0_ctx", "t0_slot", "v1", "logit", "value", "v2", "energy"):
                        self.assertLess(res["pt"][k], 1e-5)

                    # Verify exact ONNX input contracts
                    m0 = onnx.load(os.path.join(out_fp16, "t0.onnx"))
                    m1 = onnx.load(os.path.join(out_fp16, "tier1.onnx"))
                    m2 = onnx.load(os.path.join(out_fp16, "tier2.onnx"))
                    self.assertEqual([i.name for i in m0.graph.input], ["roster_static", "rnecro"] if psn else ["roster_static"])
                    self.assertEqual(
                        [i.name for i in m1.graph.input],
                        ["rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx"] + (["rnecro"] if psn else []),
                    )
                    # Hot compact tier2.onnx ALWAYS has the exact 8 inputs (ZERO new tensor inputs for s22!)
                    self.assertEqual(len(m2.graph.input), 8)
                    m2e = onnx.load(os.path.join(out_fp16, "tier2_energy.onnx"))
                    self.assertEqual(len(m2e.graph.input), 7)
                    with open(os.path.join(out_fp16, "lattice.json")) as f:
                        lat = json.load(f)
                    self.assertEqual(lat["n_global_scalars"], ns)
                    self.assertEqual(lat["per_side_necro"], psn)

                    # Verify --t1-int8 calibration works for BOTH s18 and s22 (no KeyError: 'rnecro'!)
                    _make_dir_versioned(data_d, version_s22=psn, seed=600 + ns, n_rosters=3, n_t1=24, n_t2=8, n_e=2)
                    res_i8 = R.reexport_dir(ckpt, dst_dir=out_i8, verify=True, t1_int8=True, cal_data=data_d, cal_samples=16)
                    self.assertEqual(res_i8["t1_int8_acc"]["n_qdq_convs"], 2)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = orig_norm, orig_gp, orig_se

    def test_upgrade_necro_scalars_synthetic_and_opt_seeding(self):
        """Verify upgrade_necro_scalars.py across BN+gpool+gpool_se AND Affine+hex_planes+vhead_res+kid_adv:
        - Exact 2 widened weights, exact column indices, t0.pt bit-identical, all other weights bit-identical.
        - opt.pt: exp_avg zero-init, exp_avg_sq cloned from rscal[13]/nscal[13], step & bn_stats_crc preserved.
        - FP64 < 1e-12, FP32 < 1e-5, ORT FP32 < 1e-5, ORT FP16 < 1e-3, non-basic sensitivity > 0, opt warm-load step.
        - Safety guards (refuses src==dst, refuses existing dst without --overwrite, refuses s22 src)."""
        orig_norm, orig_gp, orig_se = SL.NORM, SL.GPOOL, SL.GPOOL_SE
        try:
            configs = [
                dict(
                    norm="bn", gpool=True, gpool_se=True, hex_planes=False,
                    kid_move_gather=True, vhead_res=False, kid_adv=False, t1_node=True, t1_trunk=False,
                ),
                dict(
                    norm="affine", gpool=True, gpool_se=False, hex_planes=True,
                    kid_move_gather=False, vhead_res=True, kid_adv=True, t1_node=False, t1_trunk=True,
                ),
            ]
            for ci, cfg in enumerate(configs):
                torch.manual_seed(800 + ci)
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = cfg["norm"], cfg["gpool"], cfg["gpool_se"]
                t0 = L.RosterT0Net(d_unit=15)
                n1 = L.PosNetArb(
                    32, 2, hex_planes=cfg["hex_planes"], d_unit=15,
                    n_global_scalars=18, per_side_necro=False,
                )
                tr = L.TrunkArb(n1)
                t2 = L.T2NetArb(
                    32, 24, 2, lview=True, energy_arch="conv3x3_pool",
                    vhead_res=cfg["vhead_res"], kid_move_gather=cfg["kid_move_gather"],
                    kid_adv=cfg["kid_adv"], d_unit=15, n_global_scalars=18, per_side_necro=False,
                )
                with torch.no_grad():
                    n1.t0_film.weight.normal_(0.0, 0.05)
                    t2.ctx_to_inp.weight.normal_(0.0, 0.05)
                    t2.spawn_gather.stat_q.weight.normal_(0.0, 0.05)
                    t2.spawn_gather.q_proj.weight.normal_(0.0, 0.05)
                    t2.kid.weight.normal_(0.0, 0.05)

                # Run 2 AdamW steps to produce realistic non-zero opt.pt moments
                main_named = (
                    [(f"t0.{n}", p) for n, p in t0.named_parameters()]
                    + [(f"t2.{n}", p) for n, p in t2.named_parameters()]
                    + [(f"net1.{n}", p) for n, p in n1.named_parameters()]
                )
                groups, gnames, gshapes, _ = L._build_opt_groups([("main", main_named, 1e-3)], 1e-4, True)
                opt = torch.optim.AdamW(groups, lr=1e-3, weight_decay=1e-4)
                rng = np.random.default_rng(900 + ci)
                case = UN._build_verify_batch(rng, batch=2, d_unit=15)
                for _ in range(2):
                    opt.zero_grad()
                    ctx, slot = t0(torch.from_numpy(case["roster_static"]))
                    h, b_p, rstat = tr.forward_trunk_with_base(
                        torch.from_numpy(case["rboard"]), torch.from_numpy(case["rterr"]),
                        torch.from_numpy(case["rscal_18"]), torch.from_numpy(case["rreinf"]),
                        torch.from_numpy(case["rtbl"]), ctx,
                    )
                    v_n, v_p = t2.forward_root_from_base(
                        h, b_p, rstat, torch.from_numpy(case["rscal_18"]), torch.from_numpy(case["rreinf"]), ctx
                    )
                    lg, vl, v2, ex = t2(
                        h, torch.from_numpy(case["rboard"]), torch.from_numpy(case["rterr"]),
                        torch.from_numpy(case["rtbl"]), ctx, slot,
                        torch.from_numpy(case["nfinal"]), torch.from_numpy(case["nflags"]),
                        torch.from_numpy(case["nreinf"]), torch.from_numpy(case["nscal_18"]),
                    )
                    (v_n.pow(2).mean() + v_p.pow(2).mean() + lg.pow(2).mean() + vl.pow(2).mean() + v2.pow(2).mean() + ex.pow(2).mean()).backward()
                    opt.step()

                t0.eval()
                n1.eval()
                t2.eval()
                opt_compat = L._opt_compat_dict(
                    gnames, gshapes, 1e-3, 1e-4, True, True, [1.0, 1.0, 1.0], False, False,
                    L._bn_stats_crc(n1, t2, t0),
                )

                with tempfile.TemporaryDirectory() as td:
                    src = os.path.join(td, "src_s18")
                    dst = os.path.join(td, "dst_s22")
                    os.makedirs(src)
                    torch.save(t0.state_dict(), os.path.join(src, "t0.pt"))
                    torch.save(n1.state_dict(), os.path.join(src, "net.pt"))
                    torch.save(t2.state_dict(), os.path.join(src, "t2.pt"))
                    torch.save({"compat": opt_compat, "state_dict": opt.state_dict()}, os.path.join(src, "opt.pt"))
                    L.export_onnx_arb(t0, tr, t2, src, dev="cpu", t1_node=cfg["t1_node"], t1_trunk=cfg["t1_trunk"], folded=True, compact=False)
                    with open(os.path.join(src, "meta.json"), "w") as f:
                        json.dump({
                            "arb_roster": True, "d_unit": 15, "d_unit_pad": 16,
                            "n_global_scalars": 18, "per_side_necro": False,
                            "t1_arch": "pos:32x2", "arch": "24x2",
                            "norm": cfg["norm"], "gpool": cfg["gpool"], "gpool_se": cfg["gpool_se"],
                            "hex_planes": cfg["hex_planes"], "kid_move_gather": cfg["kid_move_gather"],
                            "vhead_res": cfg["vhead_res"], "kid_adv": cfg["kid_adv"],
                            "energy_arch": "conv3x3_pool", "t1_node": cfg["t1_node"], "t1_trunk": cfg["t1_trunk"],
                        }, f)

                    def _sha(path):
                        with open(path, "rb") as fh:
                            return hashlib.sha256(fh.read()).hexdigest()

                    src_hashes = {
                        fn: _sha(os.path.join(src, fn))
                        for fn in ("t0.pt", "net.pt", "t2.pt", "opt.pt", "meta.json", "lattice.json")
                    }

                    res = UN.upgrade_dir(src, dst, overwrite=False, verify=True, seed=2026 + ci)
                    self.assertEqual(len(res["widened_params"]), 2)
                    self.assertEqual(len(res["widened_opt"]), 2)
                    self.assertTrue(res["verify"]["opt"]["warm_loaded"])

                    # Verify src was never touched
                    for fn, h0 in src_hashes.items():
                        self.assertEqual(h0, _sha(os.path.join(src, fn)))

                    # Verify exact opt.pt exp_avg=0.0 and exp_avg_sq=clone[seed_idx] on the 4 new columns
                    old_opt_p = torch.load(os.path.join(src, "opt.pt"), map_location="cpu", weights_only=False)
                    new_opt_p = torch.load(os.path.join(dst, "opt.pt"), map_location="cpu", weights_only=False)
                    for name, _osh, _nsh, pid, ins, seed_i in res["widened_opt"]:
                        st_old = old_opt_p["state_dict"]["state"][pid]
                        st_new = new_opt_p["state_dict"]["state"][pid]
                        self.assertEqual(float(st_new["step"]), float(st_old["step"]))
                        self.assertEqual(float(st_new["exp_avg"][:, ins : ins + 4].abs().max()), 0.0)
                        for j in range(4):
                            torch.testing.assert_close(
                                st_new["exp_avg_sq"][:, ins + j],
                                st_old["exp_avg_sq"][:, seed_i],
                                atol=0.0, rtol=0.0,
                            )

                    # Verify metadata in dst
                    with open(os.path.join(dst, "meta.json")) as f:
                        dm = json.load(f)
                    with open(os.path.join(dst, "lattice.json")) as f:
                        dl = json.load(f)
                    self.assertEqual(dm["n_global_scalars"], 22)
                    self.assertTrue(dm["per_side_necro"])
                    self.assertEqual(dl["n_global_scalars"], 22)
                    self.assertTrue(dl["per_side_necro"])
                    self.assertTrue(dl["arb_folded"])

                    # Safety guards
                    with self.assertRaises(FileExistsError):
                        UN.upgrade_dir(src, dst, overwrite=False, verify=False)
                    with self.assertRaises(ValueError):
                        UN.upgrade_dir(src, src, overwrite=True, verify=False)
                    with self.assertRaises(ValueError):
                        UN.upgrade_dir(dst, os.path.join(td, "dst2"), overwrite=False, verify=False)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = orig_norm, orig_gp, orig_se

    def test_upgrade_necro_scalars_against_real_gen600(self):
        cands = [
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/models/minions/board10/nets/gen600"),
            "/home/matir/playground/data/models/minions/board10/nets/gen600",
        ]
        src600 = next((c for c in cands if os.path.isdir(c) and os.path.exists(os.path.join(c, "t0.pt"))), None)
        if src600 is None:
            self.skipTest("gen600 checkpoint not found on disk")
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "gen600_necro22")
            res = UN.upgrade_dir(src600, dst, overwrite=False, verify=True, seed=20261209)
            self.assertEqual(len(res["widened_params"]), 2)
            self.assertEqual(len(res["widened_opt"]), 2)
            self.assertTrue(res["verify"]["opt"]["warm_loaded"])
            for k, v in res["verify"]["fp64"].items():
                self.assertLess(v, 1e-12, f"gen600.fp64.{k}={v}")
            for k, v in res["verify"]["fp32"].items():
                self.assertLess(v, 1e-5, f"gen600.fp32.{k}={v}")
            self.assertGreater(res["verify"]["nonbasic_deltas"]["yh_base"], 0.0)
            self.assertGreater(res["verify"]["nonbasic_deltas"]["logit"], 0.0)


def _ref_arb_expand_base_planes_bmm(rboard, rterr, rtbl, eye53, terr_lut, necro_vec, zombie_vec, d_unit, rnecro=None):
    """Pure EYE53 + bmm reference for `_arb_expand_base_planes`."""
    d = int(d_unit)
    if rnecro is None:
        u26_my, z1 = L._arb_build_u26(rtbl, necro_vec, zombie_vec)
        u26_opp = u26_my
    else:
        rn = rnecro.to(dtype=rtbl.dtype)
        u26_my, z1 = L._arb_build_u26(rtbl, necro_vec, zombie_vec, necro_override=rn[:, 0:1, :])
        u26_opp, _ = L._arb_build_u26(rtbl, necro_vec, zombie_vec, necro_override=rn[:, 1:2, :])
    z26 = u26_my * 0.0
    z1_26 = torch.cat([z1, z1], dim=2)
    cell_lut = torch.cat([z1_26, torch.cat([u26_my, z26], dim=2), torch.cat([z26, u26_opp], dim=2)], dim=1)
    oh = eye53.to(dtype=rtbl.dtype).index_select(0, rboard.reshape(-1).long()).reshape(-1, L.CELLS, 53)
    board_stats = torch.bmm(oh, cell_lut).transpose(1, 2).reshape(-1, 2 * d, L.N, L.N)
    terr = terr_lut.to(dtype=rtbl.dtype).index_select(0, rterr.reshape(-1).long()).reshape(-1, L.CELLS, 2).transpose(1, 2).reshape(-1, 2, L.N, L.N)
    return torch.cat([board_stats, terr], dim=1), u26_my, z1


def _ref_arb_expand_t2_planes_bmm(
    rboard, rterr, rtbl, nfinal, nflags, eye53, eye27, terr_lut, flags_lut, necro_vec, zombie_vec, d_unit, rnecro=None
):
    """Pure EYE53 + EYE27 + bmm reference for `_arb_expand_t2_planes`."""
    d = int(d_unit)
    base_p, u26_my, z1 = _ref_arb_expand_base_planes_bmm(
        rboard, rterr, rtbl, eye53, terr_lut, necro_vec, zombie_vec, d, rnecro=rnecro
    )
    final_lut = torch.cat([z1, u26_my], dim=1)
    oh_f = eye27.to(dtype=rtbl.dtype).index_select(0, nfinal.reshape(-1).long()).reshape(-1, L.CELLS, 27)
    final_stats = torch.bmm(oh_f, final_lut).transpose(1, 2).reshape(-1, d, L.N, L.N)
    fl = flags_lut.to(dtype=rtbl.dtype).index_select(0, nflags.reshape(-1).long()).reshape(-1, L.CELLS, 6).transpose(1, 2).reshape(-1, 6, L.N, L.N)
    return torch.cat([base_p, fl[:, :4], final_stats, fl[:, 4:]], dim=1)


def _ref_holdout_crc_4call(roster_ids, rboard, rterr, rreinf, rscal, holdout_every, roster_crcs):
    """Original 4-call CRC32 reference for `arb_board_state_holdout_mask`."""
    import zlib

    n = len(roster_ids)
    if n == 0 or holdout_every <= 0:
        return np.zeros(n, dtype=bool)
    out = np.empty(n, dtype=bool)
    r_crcs = np.asarray(roster_crcs, dtype=np.uint32)
    rids = np.asarray(roster_ids, dtype=np.int64)
    rb = np.ascontiguousarray(rboard, dtype=np.uint8)
    rt = np.ascontiguousarray(rterr, dtype=np.uint8)
    rr = np.ascontiguousarray(rreinf, dtype=np.uint8).reshape(n, -1)
    rs = np.asarray(rscal, dtype=np.float32)[:, : L.N_GLOBAL_SCALARS_S18]
    rs = np.ascontiguousarray(np.where(rs == 0.0, np.float32(0.0), rs), dtype="<f4")
    c_rb, c_rt, c_rr, c_rs = rb.shape[1], rt.shape[1], rr.shape[1], rs.shape[1] * 4
    mv_rb = memoryview(rb).cast("B")
    mv_rt = memoryview(rt).cast("B")
    mv_rr = memoryview(rr).cast("B")
    mv_rs = memoryview(rs).cast("B")
    for i in range(n):
        c = int(r_crcs[rids[i]])
        c = zlib.crc32(mv_rb[i * c_rb : (i + 1) * c_rb], c)
        c = zlib.crc32(mv_rt[i * c_rt : (i + 1) * c_rt], c)
        c = zlib.crc32(mv_rr[i * c_rr : (i + 1) * c_rr], c)
        c = zlib.crc32(mv_rs[i * c_rs : (i + 1) * c_rs], c)
        out[i] = (c % holdout_every) == 0
    return out


class TestOpt4PyTrainingOptimizations(unittest.TestCase):
    """100%-lossless Python training optimization parity tests (opt4-impl-py):
      1. Memmap `ArbESet` vs reference across mixed s18/v1 + s22/v2 chunks + min_visits + holdout mask.
      2. Direct LUT gather + root-factored `forward_energy_factored` + `_lview_fates_key_from_nflags`
         + `need_ehead=False` + reused `base_p` parity (FP64 < 1e-12, FP32 < 1e-6, forward + grads).
      3. Packed 1-call holdout CRC, parallel `load_t1_arb`/`load_t2_arb`, branchless `t1_loss_from_logit`,
         and fused AdamW `opt.pt` compatibility.
      4. `--export-only --t1-int8` CLI end-to-end verification.
    """

    def _make_mlae_chunk(self, rng, n_scalars, groups_spec, n_rosters, orphan_leading=0):
        dt = L.MLAE_DTYPE if n_scalars == L.N_GLOBAL_SCALARS else L.MLAE_DTYPE_S18
        total = orphan_leading + sum(1 + nk for nk, _ in groups_spec)
        recs = np.zeros(total, dtype=dt)
        pos = 0
        for _ in range(orphan_leading):
            recs["kind"][pos] = 1
            recs["side"][pos] = int(rng.integers(0, 2))
            recs["roster_idx"][pos] = int(rng.integers(0, n_rosters))
            recs["visits"][pos] = 5.0
            recs["q"][pos] = 0.5
            recs["sv"][pos] = 0.5
            recs["prior"][pos] = 0.1
            pos += 1
        for nk, base_v in groups_spec:
            recs["kind"][pos] = 0
            recs["side"][pos] = int(rng.integers(0, 2))
            recs["roster_idx"][pos] = int(rng.integers(0, n_rosters))
            recs["visits"][pos] = float(base_v * nk)
            recs["q"][pos] = float(rng.uniform(0.1, 0.9))
            recs["sv"][pos] = np.nan
            recs["prior"][pos] = 1.0
            recs["scal"][pos] = rng.uniform(-0.5, 1.5, size=(n_scalars,)).astype(np.float32)
            recs["c0"][pos] = rng.integers(0, 53, size=(L.CELLS,), dtype=np.uint8)
            recs["c1"][pos] = rng.integers(0, 4, size=(L.CELLS,), dtype=np.uint8)
            recs["reinf"][pos] = rng.integers(0, 4, size=(L.MAX_ROSTER_SLOTS, 2), dtype=np.uint8)
            pos += 1
            for k in range(nk):
                recs["kind"][pos] = 1
                recs["side"][pos] = recs["side"][pos - k - 1]
                recs["roster_idx"][pos] = recs["roster_idx"][pos - k - 1]
                recs["visits"][pos] = float(base_v + (k % 3))
                recs["q"][pos] = float(rng.uniform(0.05, 0.95))
                recs["sv"][pos] = float(rng.uniform(0.05, 0.95))
                recs["prior"][pos] = float(rng.uniform(0.01, 0.5))
                recs["scal"][pos] = rng.uniform(-0.5, 1.5, size=(n_scalars,)).astype(np.float32)
                recs["c0"][pos] = rng.integers(0, 27, size=(L.CELLS,), dtype=np.uint8)
                recs["c1"][pos] = rng.integers(0, 64, size=(L.CELLS,), dtype=np.uint8)
                recs["reinf"][pos] = rng.integers(0, 4, size=(L.MAX_ROSTER_SLOTS, 2), dtype=np.uint8)
                pos += 1
        return recs

    def test_arb_eset_memmap_mixed_s18_v1_s22_v2_parity(self):
        rng = np.random.default_rng(20261209)
        r_v1 = np.zeros(2, dtype=L.MLRS_V1_DTYPE)
        e0 = L.make_classic_mlrs_entry(slot_perm=(0, 1, 2, 3))
        e1 = L.make_classic_mlrs_entry(slot_perm=(4, 5, 6, 7))
        r_v1[0]["slots"] = e0["slots"]
        r_v1[0]["avail"] = e0["avail"]
        r_v1[1]["slots"] = e1["slots"]
        r_v1[1]["avail"] = e1["avail"]

        r_v2 = np.zeros(2, dtype=L.MLRS_V2_DTYPE)
        r_v2[0] = L.make_classic_mlrs_entry(slot_perm=(0, 1, 2, 3), necro_p0="arcane", necro_p1="ranged")
        r_v2[1] = L.make_classic_mlrs_entry(slot_perm=(8, 9, 10, 11), necro_p0="deadly", necro_p1="basic")

        with tempfile.TemporaryDirectory() as td:
            d1 = os.path.join(td, "gen1")
            d2 = os.path.join(td, "gen2")
            os.makedirs(os.path.join(d1, "t1e"))
            os.makedirs(os.path.join(d2, "t1e"))

            c1_0 = self._make_mlae_chunk(rng, 18, [(4, 5), (6, 20)], 2, orphan_leading=2)
            c1_1 = self._make_mlae_chunk(rng, 22, [(5, 30), (3, 2)], 2, orphan_leading=0)
            c1_2 = np.zeros(0, dtype=L.MLAE_DTYPE)
            c2_0 = self._make_mlae_chunk(rng, 22, [(7, 25)], 2, orphan_leading=0)
            c2_1 = self._make_mlae_chunk(rng, 18, [(4, 40), (3, 1)], 2, orphan_leading=0)

            for path, recs, r_arr in (
                (os.path.join(d1, "t1e", "chunk_0000.bin"), c1_0, r_v1),
                (os.path.join(d1, "t1e", "chunk_0001.bin"), c1_1, r_v2),
                (os.path.join(d1, "t1e", "chunk_0002.bin"), c1_2, r_v2),
                (os.path.join(d2, "t1e", "chunk_0000.bin"), c2_0, r_v2),
                (os.path.join(d2, "t1e", "chunk_0001.bin"), c2_1, r_v1),
            ):
                L.write_mlae(path, recs)
                L.write_mlrs(path[:-4] + ".rosters", r_arr)

            for target_ns in (L.N_GLOBAL_SCALARS, L.N_GLOBAL_SCALARS_S18):
                for min_v in (0, 50):
                    # Reference: full in-memory load
                    ref_bank = L.RosterBank(d_unit=L.D_UNIT)
                    out_dt = L.MLAE_DTYPE if target_ns == L.N_GLOBAL_SCALARS else L.MLAE_DTYPE_S18
                    chunks_meta = [
                        (d1, os.path.join(d1, "t1e", "chunk_0000.bin"), L.MLAE_REC_BYTES_S18),
                        (d1, os.path.join(d1, "t1e", "chunk_0001.bin"), L.MLAE_REC_BYTES),
                        (d2, os.path.join(d2, "t1e", "chunk_0000.bin"), L.MLAE_REC_BYTES),
                        (d2, os.path.join(d2, "t1e", "chunk_0001.bin"), L.MLAE_REC_BYTES_S18),
                    ]
                    ref_recs_l, ref_rids_l = [], []
                    for _, p, rb in chunks_meta:
                        cnt, _ = L._read_header_any(p, L.MLAE_MAGIC, (L.MLAE_REC_BYTES_S18, L.MLAE_REC_BYTES))
                        arr = np.empty(cnt, out_dt)
                        L._read_mlae_into(p, arr, rb, target_ns)
                        pids = ref_bank.add_mlrs_file(p[:-4] + ".rosters")
                        ref_rids_l.append(ref_bank.map_records(pids, arr["roster_idx"], arr["side"]))
                        ref_recs_l.append(arr)
                    ref_recs = np.concatenate(ref_recs_l)
                    ref_rids = np.concatenate(ref_rids_l)
                    starts = np.flatnonzero(ref_recs["kind"] == 0)
                    first = int(starts[0])
                    if min_v > 0:
                        vf = ref_recs["visits"][first:].astype(np.float64)
                        vf[ref_recs["kind"][first:] != 1] = 0.0
                        ref_keep_g = np.add.reduceat(vf, starts - first) >= min_v
                    else:
                        ref_keep_g = np.ones(len(starts), dtype=bool)
                    lens = np.empty(len(starts), dtype=np.int64)
                    lens[:-1] = starts[1:] - starts[:-1]
                    lens[-1] = len(ref_recs) - starts[-1]
                    keep_idx = first + np.flatnonzero(np.repeat(ref_keep_g, lens))
                    ref_es = L.ArbESet(ref_recs[keep_idx], ref_rids[keep_idx], ref_bank, "cpu")

                    # Memmap loader
                    mm_bank = L.RosterBank(d_unit=L.D_UNIT)
                    mm_es, gd, keep_g = L.ArbESet.from_dirs([d1, d2], mm_bank, "cpu", min_visits=min_v, n_scalars=target_ns)
                    self.assertIsNotNone(mm_es._mms)
                    self.assertIsNone(mm_es.c0_cpu)
                    self.assertEqual(gd, [(d1, 4), (d2, 3)])
                    np.testing.assert_array_equal(keep_g, ref_keep_g)
                    self.assertEqual(mm_es.n, ref_es.n)
                    self.assertEqual(len(mm_bank), len(ref_bank))
                    np.testing.assert_array_equal(mm_bank.static_numpy(), ref_bank.static_numpy())
                    np.testing.assert_array_equal(mm_bank.necro_numpy(), ref_bank.necro_numpy())
                    np.testing.assert_array_equal(mm_bank.crc_numpy(), ref_bank.crc_numpy())
                    self.assertTrue(torch.equal(mm_es.rids_cpu, ref_es.rids_cpu))
                    self.assertTrue(torch.equal(mm_es.nkids_cpu, ref_es.nkids_cpu))
                    self.assertTrue(torch.equal(mm_es.off_cpu, ref_es.off_cpu))
                    self.assertTrue(torch.equal(mm_es.root_cpu, ref_es.root_cpu))
                    self.assertTrue(torch.equal(mm_es.child_cpu, ref_es.child_cpu))
                    self.assertTrue(torch.equal(mm_es.cgroup, ref_es.cgroup))
                    self.assertTrue(torch.equal(mm_es.visits, ref_es.visits))
                    self.assertTrue(torch.equal(mm_es.q, ref_es.q))

                    # Holdout mask parity
                    mm_rbs = mm_es.root_board_state_cpu()
                    ref_rbs = ref_es.root_board_state_cpu()
                    for a, b in zip(mm_rbs, ref_rbs):
                        np.testing.assert_array_equal(a, b)
                    mm_ho = L.arb_board_state_holdout_mask(*mm_rbs, 3, mm_bank.crc_numpy())
                    ref_ho = _ref_holdout_crc_4call(*ref_rbs, 3, ref_bank.crc_numpy())
                    np.testing.assert_array_equal(mm_ho, ref_ho)

                    # Multi-chunk unordered & empty root_rows_dev / child_rows_dev parity
                    g_perm = torch.from_numpy(rng.permutation(mm_es.n).astype(np.int64))
                    for g_sel in (g_perm, torch.tensor([0], dtype=torch.int64), torch.empty(0, dtype=torch.int64)):
                        for a, b in zip(mm_es.root_rows_dev(g_sel), ref_es.root_rows_dev(g_sel)):
                            self.assertTrue(torch.equal(a, b))
                    c_perm = mm_es.child_cpu[torch.from_numpy(rng.permutation(len(mm_es.child_cpu)).astype(np.int64))]
                    for r_sel in (c_perm, mm_es.child_cpu[:2], torch.empty(0, dtype=torch.int64)):
                        for a, b in zip(mm_es.child_rows_dev(r_sel), ref_es.child_rows_dev(r_sel)):
                            self.assertTrue(torch.equal(a, b))

    def test_direct_lut_and_root_factored_energy_and_need_ehead_parity(self):
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            for n_scalars, per_side_necro in ((22, True), (18, False)):
                for dtype_name, dt, tol in (("fp64", torch.float64, 1e-12), ("fp32", torch.float32, 1e-6)):
                    torch.manual_seed(1234 + n_scalars)
                    t0 = L.RosterT0Net(d_unit=L.D_UNIT).to(dtype=dt)
                    n1 = L.PosNetArb(
                        16, 2, d_unit=L.D_UNIT, n_global_scalars=n_scalars, per_side_necro=per_side_necro
                    ).to(dtype=dt)
                    t2 = L.T2NetArb(
                        16, 12, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True,
                        d_unit=L.D_UNIT, n_global_scalars=n_scalars, per_side_necro=per_side_necro,
                    ).to(dtype=dt)
                    # Non-zero init for zero-init heads so all paths contribute non-trivially
                    with torch.no_grad():
                        n1.stem[0].weight.normal_(0.0, 0.1)
                        n1.t0_film.weight.normal_(0.0, 0.1)
                        t2.ctx_to_inp.weight.normal_(0.0, 0.1)
                        t2.kid.weight.normal_(0.0, 0.1)
                        t2.kid.bias.normal_(0.0, 0.1)
                    # Freeze BN so batch stats don't confound exact algebraic parity
                    for m in list(n1.modules()) + list(t2.modules()):
                        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                            m.eval()
                    trunk = L.TrunkArb(n1, update_unused_head_bn=False)

                    G = 4
                    kids_per_g = [3, 5, 2, 4]
                    M = sum(kids_per_g)
                    grp = torch.repeat_interleave(torch.arange(G, dtype=torch.int64), torch.tensor(kids_per_g))
                    rng = np.random.default_rng(77 + n_scalars)
                    rs_r = torch.from_numpy(rng.standard_normal((G, L.MAX_ROSTER_SLOTS, L.D_UNIT + 2))).to(dtype=dt)
                    rtbl_r = rs_r[:, :, : L.D_UNIT]
                    rnecro_r = torch.from_numpy(rng.standard_normal((G, 2, L.D_UNIT))).to(dtype=dt) if per_side_necro else None
                    rboard_r = torch.from_numpy(rng.integers(0, 53, size=(G, L.CELLS), dtype=np.int32))
                    rterr_r = torch.from_numpy(rng.integers(0, 4, size=(G, L.CELLS), dtype=np.int32))
                    rreinf_r = torch.from_numpy(rng.integers(0, 4, size=(G, L.MAX_ROSTER_SLOTS, 2))).to(dtype=dt)
                    rscal_r = torch.from_numpy(rng.standard_normal((G, n_scalars))).to(dtype=dt)

                    nfinal_c = torch.from_numpy(rng.integers(0, 27, size=(M, L.CELLS), dtype=np.int32))
                    nflags_c = torch.from_numpy(rng.integers(0, 64, size=(M, L.CELLS), dtype=np.int32))
                    nreinf_c = torch.from_numpy(rng.integers(0, 4, size=(M, L.MAX_ROSTER_SLOTS, 2))).to(dtype=dt)
                    nscal_c = torch.from_numpy(rng.standard_normal((M, n_scalars))).to(dtype=dt)

                    # 1. Direct LUT gather vs EYE53/EYE27 bmm reference
                    rboard_c = rboard_r.index_select(0, grp)
                    rterr_c = rterr_r.index_select(0, grp)
                    rtbl_c = rtbl_r.index_select(0, grp)
                    rnecro_c = rnecro_r.index_select(0, grp) if rnecro_r is not None else None
                    p_ref = _ref_arb_expand_t2_planes_bmm(
                        rboard_c, rterr_c, rtbl_c, nfinal_c, nflags_c,
                        t2.eye53, t2.eye27, t2.terr_lut, t2.flags_lut, t2.necro_vec, t2.zombie_vec,
                        L.D_UNIT, rnecro=rnecro_c,
                    )
                    p_fast = t2.expand_planes(rboard_c, rterr_c, rtbl_c, nfinal_c, nflags_c, rnecro=rnecro_c)
                    self.assertEqual((p_ref - p_fast).abs().max().item(), 0.0, f"LUT gather mismatch ({dtype_name})")

                    # 2. _lview_fates_key_from_nflags vs _lview_fates_key(planes) in _pairwise_ver_chunk_loss
                    q_all = torch.from_numpy(rng.uniform(0.1, 0.9, size=(M,))).to(dtype=torch.float32)
                    vis_all = torch.from_numpy(rng.integers(1, 50, size=(M,))).float()
                    sv_all = torch.from_numpy(rng.uniform(0.1, 0.9, size=(M,))).float()
                    e_probe = torch.from_numpy(rng.standard_normal((M,))).float()
                    nvers = [2, 3, 2, 2]
                    nbads = [c - nv for c, nv in zip(kids_per_g, nvers)]
                    tau2 = 0.032 / (vis_all - 1.0).clamp(min=1.0).pow(0.53)
                    loss_p = L._pairwise_ver_chunk_loss(
                        e_probe, q_all, kids_per_g, nvers, nbads, G,
                        pair_rel=True, tau2_all=tau2, wf_weight=0.3, wf_dq=0.006,
                        planes=p_ref.float(), energy_l2=1e-4, v0_w=0.2, v0_tau=0.05,
                        vis_all=vis_all, sv_all=sv_all, grp_dev=grp,
                    )
                    loss_f = L._pairwise_ver_chunk_loss(
                        e_probe, q_all, kids_per_g, nvers, nbads, G,
                        pair_rel=True, tau2_all=tau2, wf_weight=0.3, wf_dq=0.006,
                        nflags=nflags_c, energy_l2=1e-4, v0_w=0.2, v0_tau=0.05,
                        vis_all=vis_all, sv_all=sv_all, grp_dev=grp,
                    )
                    self.assertEqual(abs(loss_p.item() - loss_f.item()), 0.0)

                    # 3. Root-factored forward_energy_factored vs expand_planes + forward_energy (outputs + grads)
                    for detach in (False, True):
                        for p in list(t0.parameters()) + list(n1.parameters()) + list(t2.parameters()):
                            p.grad = None
                        ctx_r_ref, _, = t0(rs_r)
                        h_ref = trunk.forward_trunk(rboard_r, rterr_r, rscal_r, rreinf_r, rtbl_r, ctx_r_ref, rnecro=rnecro_r)
                        e_ref = t2.forward_energy(
                            h_ref, grp, p_ref, nscal_c, nreinf_c, rtbl_c, ctx_r_ref.index_select(0, grp), detach=detach
                        )
                        (e_ref * torch.linspace(0.5, 1.5, M, dtype=dt)).mean().backward()
                        ref_grads = {
                            k: (None if p.grad is None else p.grad.detach().clone())
                            for k, p in (
                                [(f"t0.{k}", p) for k, p in t0.named_parameters()]
                                + [(f"n1.{k}", p) for k, p in n1.named_parameters()]
                                + [(f"t2.{k}", p) for k, p in t2.named_parameters()]
                            )
                        }

                        for p in list(t0.parameters()) + list(n1.parameters()) + list(t2.parameters()):
                            p.grad = None
                        ctx_r_opt, _ = t0(rs_r)
                        h_opt, base_p_r, _ = trunk.forward_trunk_with_base(
                            rboard_r, rterr_r, rscal_r, rreinf_r, rtbl_r, ctx_r_opt, rnecro=rnecro_r
                        )
                        e_opt = t2.forward_energy_factored(
                            h_opt, base_p_r, ctx_r_opt, rtbl_r, grp, nfinal_c, nflags_c, nscal_c, nreinf_c,
                            rnecro_roots=rnecro_r, detach=detach,
                        )
                        (e_opt * torch.linspace(0.5, 1.5, M, dtype=dt)).mean().backward()
                        self.assertLess(
                            (e_ref - e_opt).abs().max().item(), tol,
                            f"forward_energy_factored output diff ({dtype_name}, ns={n_scalars}, detach={detach})",
                        )
                        for k, p in (
                            [(f"t0.{k}", p) for k, p in t0.named_parameters()]
                            + [(f"n1.{k}", p) for k, p in n1.named_parameters()]
                            + [(f"t2.{k}", p) for k, p in t2.named_parameters()]
                        ):
                            rg = ref_grads[k]
                            if rg is None:
                                self.assertIsNone(p.grad, f"unexpected grad for {k}")
                            else:
                                self.assertIsNotNone(p.grad, f"missing grad for {k}")
                                self.assertLess(
                                    (rg - p.grad).abs().max().item(), tol,
                                    f"grad diff for {k} ({dtype_name}, ns={n_scalars}, detach={detach})",
                                )

                    # 4. T2NetArb.forward(..., base_p=base_p, need_ehead=False) vs full forward (outputs + grads)
                    for p in list(t0.parameters()) + list(n1.parameters()) + list(t2.parameters()):
                        p.grad = None
                    ctx1, slot1 = t0(rs_r)
                    h1 = trunk.forward_trunk(rboard_r, rterr_r, rscal_r, rreinf_r, rtbl_r, ctx1, rnecro=rnecro_r)
                    lg_ref, vl_ref, v_ref, _ = t2(
                        h1, rboard_r, rterr_r, rtbl_r, ctx1, slot1,
                        nfinal_c[:G], nflags_c[:G], nreinf_c[:G], nscal_c[:G], rnecro=rnecro_r,
                    )
                    (lg_ref.mean() + vl_ref.mean() + v_ref.mean()).backward()
                    fwd_ref_grads = {
                        k: (None if p.grad is None else p.grad.detach().clone())
                        for k, p in (
                            [(f"t0.{k}", p) for k, p in t0.named_parameters()]
                            + [(f"n1.{k}", p) for k, p in n1.named_parameters()]
                            + [(f"t2.{k}", p) for k, p in t2.named_parameters()]
                        )
                    }

                    for p in list(t0.parameters()) + list(n1.parameters()) + list(t2.parameters()):
                        p.grad = None
                    ctx2, slot2 = t0(rs_r)
                    h2, bp2, _ = trunk.forward_trunk_with_base(
                        rboard_r, rterr_r, rscal_r, rreinf_r, rtbl_r, ctx2, rnecro=rnecro_r
                    )
                    lg_opt, vl_opt, v_opt, extra_opt = t2(
                        h2, rboard_r, rterr_r, rtbl_r, ctx2, slot2,
                        nfinal_c[:G], nflags_c[:G], nreinf_c[:G], nscal_c[:G],
                        rnecro=rnecro_r, base_p=bp2, need_ehead=False,
                    )
                    self.assertEqual(extra_opt.shape, (G, 1))
                    (lg_opt.mean() + vl_opt.mean() + v_opt.mean()).backward()
                    self.assertLess((lg_ref - lg_opt).abs().max().item(), tol)
                    self.assertLess((vl_ref - vl_opt).abs().max().item(), tol)
                    self.assertLess((v_ref - v_opt).abs().max().item(), tol)
                    for k, p in t2.ehead.named_parameters():
                        self.assertIsNone(p.grad, f"ehead param {k} should have None grad when need_ehead=False")
                    for k, p in (
                        [(f"t0.{k}", p) for k, p in t0.named_parameters()]
                        + [(f"n1.{k}", p) for k, p in n1.named_parameters()]
                        + [(f"t2.{k}", p) for k, p in t2.named_parameters()]
                    ):
                        rg = fwd_ref_grads[k]
                        if k.startswith("t2.ehead."):
                            self.assertIsNone(p.grad)
                            if rg is not None:
                                self.assertEqual(rg.abs().max().item(), 0.0)
                        elif rg is None:
                            self.assertIsNone(p.grad)
                        else:
                            self.assertIsNotNone(p.grad, f"missing grad for {k}")
                            self.assertLess((rg - p.grad).abs().max().item(), tol)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    def test_packed_holdout_crc_parallel_loaders_and_fused_opt_compat(self):
        rng = np.random.default_rng(20261210)
        # 1. Packed 1-call holdout CRC vs 4-call reference (incl. -0.0 normalization and s22 tail invariance)
        n = 128
        r_crcs = rng.integers(0, 2**32 - 1, size=(5,), dtype=np.uint32)
        rids = rng.integers(0, 5, size=(n,), dtype=np.int32)
        rb = rng.integers(0, 53, size=(n, L.CELLS), dtype=np.uint8)
        rt = rng.integers(0, 4, size=(n, L.CELLS), dtype=np.uint8)
        rr = rng.integers(0, 5, size=(n, L.MAX_ROSTER_SLOTS, 2), dtype=np.uint8)
        rs22 = rng.standard_normal((n, L.N_GLOBAL_SCALARS)).astype(np.float32)
        rs22[0::3, 0] = np.float32(-0.0)
        rs22_mut = rs22.copy()
        rs22_mut[:, L.N_GLOBAL_SCALARS_S18 :] += 123.0
        m_fast = L.arb_board_state_holdout_mask(rids, rb, rt, rr, rs22, 5, r_crcs)
        m_ref = _ref_holdout_crc_4call(rids, rb, rt, rr, rs22, 5, r_crcs)
        m_mut = L.arb_board_state_holdout_mask(rids, rb, rt, rr, rs22_mut, 5, r_crcs)
        np.testing.assert_array_equal(m_fast, m_ref)
        np.testing.assert_array_equal(m_fast, m_mut)

        # 2. Parallel load_t1_arb & load_t2_arb parity across mixed s18/v1 + s22/v2 chunks
        r_v1 = np.zeros(1, dtype=L.MLRS_V1_DTYPE)
        e0 = L.make_classic_mlrs_entry(slot_perm=(0, 1, 2, 3))
        r_v1[0]["slots"] = e0["slots"]
        r_v1[0]["avail"] = e0["avail"]
        r_v2 = np.zeros(1, dtype=L.MLRS_V2_DTYPE)
        r_v2[0] = L.make_classic_mlrs_entry(slot_perm=(4, 5, 6, 7), necro_p0="arcane", necro_p1="basic")
        with tempfile.TemporaryDirectory() as td:
            d1 = os.path.join(td, "g1")
            os.makedirs(os.path.join(d1, "t1"))
            os.makedirs(os.path.join(d1, "t2"))
            t1_a = np.zeros(5, dtype=L.MSTA_DTYPE_S18)
            t1_a["rscal"] = rng.standard_normal((5, 18)).astype(np.float32)
            t1_b = np.zeros(4, dtype=L.MSTA_DTYPE)
            t1_b["rscal"] = rng.standard_normal((4, 22)).astype(np.float32)
            t1_b["side"] = 1
            L.write_msta(os.path.join(d1, "t1", "chunk_0000.bin"), t1_a)
            L.write_mlrs(os.path.join(d1, "t1", "chunk_0000.rosters"), r_v1)
            L.write_msta(os.path.join(d1, "t1", "chunk_0001.bin"), t1_b)
            L.write_mlrs(os.path.join(d1, "t1", "chunk_0001.rosters"), r_v2)

            b1 = L.RosterBank(d_unit=L.D_UNIT)
            recs1, rids1, nf1 = L.load_t1_arb([d1], b1, n_scalars=22)
            self.assertEqual((len(recs1), nf1, len(b1)), (9, 2, 4))
            np.testing.assert_allclose(recs1["rscal"][:5], L.pad_necro_scalars(t1_a["rscal"]), atol=0.0)
            np.testing.assert_allclose(recs1["rscal"][5:], t1_b["rscal"], atol=0.0)
            self.assertEqual(int(rids1[0]), 0)
            self.assertEqual(int(rids1[5]), 3)

            t2_a = np.zeros(3, dtype=L.MLA2_DTYPE_S18)
            t2_a["kids"] = [2, 1, 2]
            t2_a["rscal"] = rng.standard_normal((3, 18)).astype(np.float32)
            k2_a = np.zeros(5, dtype=L.KID_DTYPE)
            k2_a["n"] = [10, 5, 8, 3, 7]
            k2_a["q"] = [0.6, 0.4, 0.5, 0.7, 0.3]
            t2_b = np.zeros(2, dtype=L.MLA2_DTYPE)
            t2_b["kids"] = [1, 2]
            t2_b["side"] = 1
            t2_b["rscal"] = rng.standard_normal((2, 22)).astype(np.float32)
            k2_b = np.zeros(3, dtype=L.KID_DTYPE)
            k2_b["n"] = [12, 6, 4]
            k2_b["q"] = [0.8, 0.2, 0.5]
            L.write_mla2(os.path.join(d1, "t2", "chunk_0000.bin"), t2_a, k2_a)
            L.write_mlrs(os.path.join(d1, "t2", "chunk_0000.rosters"), r_v1)
            L.write_mla2(os.path.join(d1, "t2", "chunk_0001.bin"), t2_b, k2_b)
            L.write_mlrs(os.path.join(d1, "t2", "chunk_0001.rosters"), r_v2)

            b2 = L.RosterBank(d_unit=L.D_UNIT)
            recs2, kids2, rids2 = L.load_t2_arb([d1], b2, sub="t2", n_scalars=22)
            self.assertEqual((len(recs2), len(kids2), len(b2)), (5, 8, 4))
            np.testing.assert_array_equal(kids2["n"], np.concatenate([k2_a["n"], k2_b["n"]]))
            self.assertEqual(L.LOAD_T2_ORIGIN, [(d1, 3), (d1, 2)])

            # End-to-end energy_loss_arb chunked (decouple_trunk) vs unchunked grad parity
            saved_et = dict(L.ENERGY_TARGET)
            saved_sl = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
            try:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
                L.ENERGY_TARGET["kind"] = "pairwise_ver"
                L.ENERGY_TARGET["pair_rel"] = True
                L.ENERGY_TARGET["within_fate_weight"] = 0.3
                L.ENERGY_TARGET["within_fate_dq"] = 0.006
                L.ENERGY_TARGET["v0_distill_weight"] = 0.0
                L.ENERGY_TARGET["strat_top"] = 0
                os.makedirs(os.path.join(d1, "t1e"))
                e_recs = self._make_mlae_chunk(rng, 22, [(6, 20), (5, 25), (7, 15)], 1)
                L.write_mlae(os.path.join(d1, "t1e", "chunk_0000.bin"), e_recs)
                L.write_mlrs(os.path.join(d1, "t1e", "chunk_0000.rosters"), r_v2)
                eb = L.RosterBank(d_unit=L.D_UNIT)
                es_e, _, _ = L.ArbESet.from_dirs([d1], eb, "cpu", min_visits=0, n_scalars=22)
                eb.to_device("cpu")
                torch.manual_seed(321)
                t0_e = L.RosterT0Net(d_unit=L.D_UNIT)
                n1_e = L.PosNetArb(16, 1, d_unit=L.D_UNIT, n_global_scalars=22, per_side_necro=True)
                t2_e = L.T2NetArb(16, 12, 1, lview=True, energy_arch="conv3x3_pool", d_unit=L.D_UNIT, n_global_scalars=22, per_side_necro=True)
                for m in list(n1_e.modules()) + list(t2_e.modules()):
                    if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                        m.eval()
                tr_e = L.TrunkArb(n1_e, update_unused_head_bn=False)
                g_sel = torch.arange(es_e.n, dtype=torch.int64)
                # Unchunked single backward
                for p in list(t0_e.parameters()) + list(n1_e.parameters()) + list(t2_e.parameters()):
                    p.grad = None
                L.ENERGY_TARGET["rng"] = np.random.default_rng(777)
                ce1, _ = L.energy_loss_arb(t0_e, tr_e, t2_e, es_e, g_sel, grad_trunk=True, max_kids=None, backward_scale=None, detach_body=False)
                (0.2 * ce1).backward()
                g1 = [None if p.grad is None else p.grad.detach().clone() for p in list(t0_e.parameters()) + list(n1_e.parameters()) + list(t2_e.parameters())]
                # Chunked decoupled backward (max_kids=7 splits across 3 chunks)
                for p in list(t0_e.parameters()) + list(n1_e.parameters()) + list(t2_e.parameters()):
                    p.grad = None
                L.ENERGY_TARGET["rng"] = np.random.default_rng(777)
                ce2, _ = L.energy_loss_arb(t0_e, tr_e, t2_e, es_e, g_sel, grad_trunk=True, max_kids=7, backward_scale=0.2, detach_body=False)
                self.assertLess(abs(ce1.item() - ce2.item()), 1e-6)
                for p, ga in zip(list(t0_e.parameters()) + list(n1_e.parameters()) + list(t2_e.parameters()), g1):
                    if ga is None:
                        self.assertIsNone(p.grad)
                    else:
                        self.assertIsNotNone(p.grad)
                        self.assertLess((ga - p.grad).abs().max().item(), 1e-6)
            finally:
                L.ENERGY_TARGET.clear()
                L.ENERGY_TARGET.update(saved_et)
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved_sl

        # 3. Branchless t1_loss_from_logit (all-False fast_out + NaN-guarded mixed fast_out)
        logit = torch.randn(8, requires_grad=True)
        ys = torch.rand(8)
        ys_nan = ys.clone()
        ys_nan[2] = float("nan")
        out = torch.rand(8)
        has_out = torch.tensor([True, False, True, True, False, True, True, False])
        fo_none = torch.zeros(8, dtype=torch.bool)
        fo_mix = torch.tensor([False, False, True, False, False, False, False, False])
        vis = torch.tensor([10.0, 20.0, 0.0, 15.0, 5.0, 8.0, 12.0, 30.0])
        idx = torch.arange(8)
        l_no_fo = L.t1_loss_from_logit(logit, ys, idx, out, has_out, 0.2, fast_out=None)
        l_false_fo = L.t1_loss_from_logit(logit, ys, idx, out, has_out, 0.2, fast_out=fo_none)
        self.assertEqual(abs(l_no_fo.item() - l_false_fo.item()), 0.0)
        l_mix = L.t1_loss_from_logit(logit, ys_nan, idx, out, has_out, 0.2, fast_out=fo_mix, vis=vis, visit_n0=10.0)
        self.assertTrue(torch.isfinite(l_mix).item())
        l_mix.backward()
        self.assertTrue(torch.isfinite(logit.grad).all().item())

        # 4. _try_load_opt_init preserves target fused flag & step device across fused=False <-> fused=True
        with tempfile.TemporaryDirectory() as td:
            p1 = torch.nn.Parameter(torch.randn(4, 4))
            opt_save = torch.optim.AdamW([{"params": [p1], "lr": 1e-3, "weight_decay": 1e-4}], fused=False)
            p1.grad = torch.randn_like(p1)
            opt_save.step()
            compat = L._opt_compat_dict([["w"]], [[[4, 4]]], 1e-3, 1e-4, False, False, None, False, False, 42)
            opt_pt = os.path.join(td, "opt.pt")
            torch.save({"compat": compat, "state_dict": opt_save.state_dict()}, opt_pt)

            p2 = torch.nn.Parameter(p1.detach().clone())
            opt_fused = torch.optim.AdamW([{"params": [p2], "lr": 1e-3, "weight_decay": 1e-4}], fused=True)
            ok, msg = L._try_load_opt_init(opt_fused, opt_pt, compat, "cpu")
            self.assertTrue(ok, msg)
            self.assertTrue(opt_fused.param_groups[0].get("fused", False))
            p2.grad = torch.randn_like(p2)
            opt_fused.step()
            self.assertTrue(torch.isfinite(p2).all().item())

    def test_export_only_t1_int8_cli(self):
        """End-to-end CPU check of `minions_lattice_learner.py --export-only --t1-int8`."""
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            with tempfile.TemporaryDirectory() as td:
                ckpt_dir = os.path.join(td, "ckpt")
                data_dir = os.path.join(td, "gen0")
                out_dir = os.path.join(td, "out")
                os.makedirs(ckpt_dir)
                os.makedirs(os.path.join(data_dir, "t1"))

                torch.manual_seed(99)
                t0 = L.RosterT0Net(d_unit=L.D_UNIT)
                n1 = L.PosNetArb(128, 1, d_unit=L.D_UNIT, n_global_scalars=22, per_side_necro=True)
                t2 = L.T2NetArb(
                    128, 16, 1, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True,
                    d_unit=L.D_UNIT, n_global_scalars=22, per_side_necro=True,
                )
                torch.save(t0.state_dict(), os.path.join(ckpt_dir, "t0.pt"))
                torch.save(n1.state_dict(), os.path.join(ckpt_dir, "net.pt"))
                torch.save(t2.state_dict(), os.path.join(ckpt_dir, "t2.pt"))

                rng = np.random.default_rng(99)
                r_v2 = np.zeros(1, dtype=L.MLRS_V2_DTYPE)
                r_v2[0] = L.make_classic_mlrs_entry(slot_perm=(0, 1, 2, 3), necro_p0="arcane", necro_p1="basic")
                recs = np.zeros(16, dtype=L.MSTA_DTYPE)
                recs["stage"] = 0
                recs["rboard"] = rng.integers(0, 53, size=(16, L.CELLS), dtype=np.uint8)
                recs["rterr"] = rng.integers(0, 4, size=(16, L.CELLS), dtype=np.uint8)
                recs["rreinf"] = rng.integers(0, 3, size=(16, L.MAX_ROSTER_SLOTS, 2), dtype=np.uint8)
                recs["rscal"] = rng.standard_normal((16, 22)).astype(np.float32)
                L.write_msta(os.path.join(data_dir, "t1", "chunk_0000.bin"), recs)
                L.write_mlrs(os.path.join(data_dir, "t1", "chunk_0000.rosters"), r_v2)

                old_argv = sys.argv
                try:
                    sys.argv = [
                        "minions_lattice_learner.py",
                        "--arb-roster", "--lview", "--lview-v2",
                        "--gpool", "--gpool-se", "--kid-move-gather", "--t1-node",
                        "--t1-arch", "pos:128x1", "--arch", "16x1",
                        "--energy-arch", "conv3x3_pool",
                        "--t0", os.path.join(ckpt_dir, "t0.pt"),
                        "--t1", os.path.join(ckpt_dir, "net.pt"),
                        "--init", os.path.join(ckpt_dir, "t2.pt"),
                        "--data", data_dir,
                        "--export-only", "--t1-int8",
                        "--seed", "42",
                        "--out", out_dir,
                    ]
                    L.main()
                finally:
                    sys.argv = old_argv

                import json
                import onnx

                with open(os.path.join(out_dir, "lattice.json")) as f:
                    lat = json.load(f)
                with open(os.path.join(out_dir, "meta.json")) as f:
                    meta = json.load(f)
                self.assertTrue(lat.get("t1_int8"))
                self.assertTrue(meta.get("t1_int8"))
                self.assertTrue(meta.get("export_only"))
                m = onnx.load(os.path.join(out_dir, "tier1.onnx"))
                ops = [n.op_type for n in m.graph.node]
                self.assertIn("QuantizeLinear", ops)
                self.assertIn("DequantizeLinear", ops)
                self.assertNotIn("GatherElements", ops)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved


def _make_dir_s36(out_dir, seed=0, n_rosters=4, n_t1_s0=12, n_t1_s3=8, n_t2_std=12, n_t2_s3=8, n_e=4):
    """Write a complete synthetic `s36/k73` chunk dir including `stage == 3` (`Stage::PickNecro`)
    T1 (`MSTA`) and T2 (`MLA2` with slots `67..72`) records."""
    rng = np.random.default_rng(seed)
    necro_pairs = [("basic", "basic"), ("arcane", "zombie"), ("deadly", "flurry"), ("ranged", "mounted")]
    rosters = np.zeros(n_rosters, dtype=L.MLRS_V2_DTYPE)
    for i in range(n_rosters):
        slots, av = _make_random_slots(rng)
        rosters[i]["slots"] = slots
        rosters[i]["avail"] = av
        p0, p1 = necro_pairs[i % len(necro_pairs)]
        L.set_mlrs_necros(rosters[i], p0, p1)

    n_t1 = n_t1_s0 + n_t1_s3
    t1 = np.zeros(n_t1, dtype=L.MSTA_DTYPE_S36)
    for i in range(n_t1):
        ri = i % n_rosters
        sd = i & 1
        is_pn = i >= n_t1_s0
        t1[i]["roster_idx"] = 0 if is_pn else ri
        t1[i]["side"] = sd
        t1[i]["stage"] = 3 if is_pn else 0
        t1[i]["visits"] = 100
        t1[i]["turn"] = 0 if is_pn else (i % 15)
        t1[i]["outcome"] = (1 if (i % 2 == 0) else 3) | (2 << 2)
        t1[i]["target"] = float(rng.uniform(0.15, 0.85))
        t1[i]["prior"] = float(rng.uniform(0.15, 0.85))
        sc = rng.uniform(0.0, 0.8, size=L.N_GLOBAL_SCALARS_S36).astype(np.float32)
        sc[9:12] = 0.0
        sc[22:34] = rng.integers(0, 2, size=12).astype(np.float32)
        sc[34] = 1.0 if is_pn else 0.0
        sc[35] = 1.0 if (is_pn and (i % 2 == 0)) else 0.0
        t1[i]["rscal"] = sc
        t1[i]["rboard"][0] = 1
        t1[i]["rboard"][99] = 27
        t1[i]["rboard"][12] = 2
        t1[i]["rterr"][4] = 1
        t1[i]["rreinf"][0, 0] = 1
    L.write_msta(os.path.join(out_dir, "t1", "chunk_0000.bin"), t1)
    L.write_mlrs(os.path.join(out_dir, "t1", "chunk_0000.rosters"), rosters)

    n_t2 = n_t2_std + n_t2_s3
    t2 = np.zeros(n_t2, dtype=L.MLA2_DTYPE_S36)
    kids = []
    for i in range(n_t2):
        ri = i % n_rosters
        sd = i & 1
        is_pn = i >= n_t2_std
        t2[i]["roster_idx"] = 0 if is_pn else ri
        t2[i]["side"] = sd
        t2[i]["stage"] = 3 if is_pn else (i % 3)
        t2[i]["sink"] = 1
        t2[i]["turn"] = 0 if is_pn else (i % 15)
        t2[i]["n"] = 60.0
        t2[i]["q"] = float(rng.uniform(0.15, 0.85))
        sc = rng.uniform(0.0, 0.8, size=L.N_GLOBAL_SCALARS_S36).astype(np.float32)
        sc[9:12] = 0.0
        sc[22:34] = rng.integers(0, 2, size=12).astype(np.float32)
        sc[34] = 1.0 if is_pn else 0.0
        sc[35] = 1.0 if (is_pn and (i % 2 == 0)) else 0.0
        t2[i]["rscal"] = sc
        t2[i]["nscal"] = sc.copy()
        t2[i]["rboard"][0] = 1
        t2[i]["rboard"][99] = 27
        t2[i]["nfinal"][0] = 0 if is_pn else 1
        t2[i]["nflags"][0] = 0 if is_pn else L.NFLAG_DECIDED
        if is_pn:
            slots_k = [L.LV_NECRO_PICK_BASE_ARB + k for k in range(L.N_ADV_NECROS)]
            t2[i]["kids"] = len(slots_k)
            for idx_k, sl in enumerate(slots_k):
                kids.append((0, sl, 0, float(1 + idx_k * 3), float(0.3 + 0.08 * idx_k)))
        else:
            slots_k = (0, 3, 41)
            t2[i]["kids"] = len(slots_k)
            for sl in slots_k:
                kids.append((0, sl, 0, 10.0, 0.5))
    L.write_mla2(os.path.join(out_dir, "t2", "chunk_0000.bin"), t2, np.array(kids, dtype=L.KID_DTYPE))
    L.write_mlrs(os.path.join(out_dir, "t2", "chunk_0000.rosters"), rosters)

    erows = []
    for g in range(n_e):
        ri = g % n_rosters
        sd = g & 1
        root = np.zeros(1, dtype=L.MLAE_DTYPE_S36)[0]
        root["kind"] = 0
        root["side"] = sd
        root["roster_idx"] = ri
        root["visits"] = 20.0
        root["q"] = 0.5
        root["sv"] = 0.5
        root["prior"] = 0.5
        sc = rng.uniform(0.0, 0.8, size=L.N_GLOBAL_SCALARS_S36).astype(np.float32)
        sc[9:12] = 0.0
        sc[22:36] = rng.integers(0, 2, size=14).astype(np.float32)
        sc[34:36] = 0.0
        root["scal"] = sc
        root["c0"][0] = 1
        root["c0"][99] = 27
        erows.append(root)
        for c_i in range(3):
            ch = np.zeros(1, dtype=L.MLAE_DTYPE_S36)[0]
            ch["kind"] = 1
            ch["side"] = sd
            ch["roster_idx"] = ri
            ch["visits"] = float(1 + c_i * 5)
            ch["q"] = 0.4 + 0.1 * c_i
            ch["sv"] = 0.5
            ch["prior"] = 0.3
            ch["scal"] = sc
            ch["c0"][0] = 1
            ch["c1"][0] = L.NFLAG_STAY if c_i == 0 else L.NFLAG_DECIDED
            erows.append(ch)
    L.write_mlae(os.path.join(out_dir, "t1e", "chunk_0000.bin"), np.array(erows, dtype=L.MLAE_DTYPE_S36))
    L.write_mlrs(os.path.join(out_dir, "t1e", "chunk_0000.rosters"), rosters)
    return rosters, t1, t2


class TestAdvNecroSelectionS36K73(unittest.TestCase):
    """Comprehensive CPU-only tests for Board-Reset Advanced Necromancer Selection (`s36/k73`):
      1. Constants, record sizes (`412B`/`804B`/`412B`), and `(ns, ls)` pairing validation.
      2. `T2NetArb.forward` slots `67..73` with zero MoveGather/SpawnGather residual (both move_gather modes).
      3. `RosterBank` side-oriented `necro_sel_pad` (incl. `arcane` vs `zombie` disambiguation!) across
         `load_t1_arb`, `load_t2_arb`, `ArbESet.from_dirs` memmap, and `load_t1_cal_inputs` / `sample_t1_cal_inputs_from_set`.
      4. `S5` `stage == 3` (`PickNecro`) T1 retention + dedicated holdout & fixed_holdout metrics + CLI training.
      5. Wave-1 compact ONNX export + ORT CPU parity + `--t1-int8` calibration for `s36/k73`.
      6. Lossless `upgrade_necro_sel.py --verify` roundtrip on synthetic checkpoints (with exact `opt.pt` surgery).
    """

    def test_s36_k73_constants_and_pairing_validation(self):
        self.assertEqual(SL.N, 10)
        self.assertEqual(L.N_GLOBAL_SCALARS_S18, 18)
        self.assertEqual(L.N_GLOBAL_SCALARS_S22, 22)
        self.assertEqual(L.N_GLOBAL_SCALARS_S36, 36)
        self.assertEqual(L.ARB_POS_SCALARS_S36, 33)
        self.assertEqual(L.LV_SLOTS_ARB_K67, 67)
        self.assertEqual(L.LV_SLOTS_ARB_K73, 73)
        self.assertEqual(L.LV_NECRO_PICK_BASE_ARB, 67)
        self.assertEqual(L.MSTA_REC_BYTES_S36, 412)
        self.assertEqual(L.MLA2_REC_BYTES_S36, 804)
        self.assertEqual(L.MLAE_REC_BYTES_S36, 412)

        self.assertEqual(L.resolve_arb_scalar_cfg(36), (36, True))
        self.assertEqual(L.resolve_arb_lv_slots(18), 67)
        self.assertEqual(L.resolve_arb_lv_slots(22), 67)
        self.assertEqual(L.resolve_arb_lv_slots(36), 73)
        with self.assertRaises(ValueError):
            L.resolve_arb_scalar_cfg(36, False)
        with self.assertRaises(ValueError):
            L.resolve_arb_lv_slots(22, 73)
        with self.assertRaises(ValueError):
            L.resolve_arb_lv_slots(36, 67)

    def test_t2net_arb_s36_k73_forward_and_zero_residual_on_pick_slots(self):
        for kid_mg in (True, False):
            torch.manual_seed(123 + int(kid_mg))
            t0 = L.RosterT0Net(d_unit=L.D_UNIT).eval()
            n1 = L.PosNetArb(32, 1, d_unit=L.D_UNIT, n_global_scalars=36, per_side_necro=True).eval()
            t2 = L.T2NetArb(
                32, 24, 1, lview=True, energy_arch="conv3x3_pool", kid_move_gather=kid_mg,
                d_unit=L.D_UNIT, n_global_scalars=36, per_side_necro=True, lv_slots=73,
            ).eval()
            with torch.no_grad():
                t2.kid.weight.normal_(0.0, 0.1)
                t2.kid.bias.normal_(0.0, 0.1)
                t2.spawn_gather.stat_q.weight.normal_(0.0, 0.1)
                t2.spawn_gather.q_proj.weight.normal_(0.0, 0.1)
                if t2.move_gather is not None:
                    t2.move_gather.q.weight.normal_(0.0, 0.1)
                    t2.move_gather.k.weight.normal_(0.0, 0.1)

                rng = np.random.default_rng(777)
                case = UNS._build_verify_batch(rng, batch=3, d_unit=L.D_UNIT)
                ctx, slot = t0(torch.from_numpy(case["roster_static"]))
                h = n1.forward_trunk(
                    torch.from_numpy(case["rboard"]), torch.from_numpy(case["rterr"]),
                    torch.from_numpy(case["rscal_36_nz"]), torch.from_numpy(case["rreinf"]),
                    torch.from_numpy(case["rtbl"]), ctx, rnecro=torch.from_numpy(case["rnecro"]),
                )
                lg, vl, v2, ex = t2(
                    h, torch.from_numpy(case["rboard"]), torch.from_numpy(case["rterr"]),
                    torch.from_numpy(case["rtbl"]), ctx, slot,
                    torch.from_numpy(case["nfinal"]), torch.from_numpy(case["nflags"]),
                    torch.from_numpy(case["nreinf"]), torch.from_numpy(case["nscal_36_nz"]),
                    rnecro=torch.from_numpy(case["rnecro"]),
                )
                self.assertEqual(tuple(lg.shape), (3, SL.CELLS * 73))
                self.assertEqual(tuple(vl.shape), (3, SL.CELLS * 73))
                # Slots 67..73 MUST equal raw kid(y) with ZERO MoveGather / SpawnGather residual
                raw_out = t2.kid(t2.last_y)
                raw_pol_pick = raw_out[:, 67:73].reshape(3, 6, SL.CELLS).transpose(1, 2)
                raw_val_pick = raw_out[:, 73 + 67 : 73 + 73].reshape(3, 6, SL.CELLS).transpose(1, 2)
                lg_3d = lg.reshape(3, SL.CELLS, 73)
                vl_3d = vl.reshape(3, SL.CELLS, 73)
                torch.testing.assert_close(lg_3d[:, :, 67:73], raw_pol_pick, atol=0.0, rtol=0.0)
                torch.testing.assert_close(vl_3d[:, :, 67:73], raw_val_pick, atol=0.0, rtol=0.0)

    def test_roster_bank_necro_sel_pad_and_mixed_s18_s22_s36_upgrade(self):
        # Verify side-oriented necro_sel_pad, explicitly testing arcane (slot 0) vs zombie (slot 1)!
        e_basic = L.make_classic_mlrs_entry(necro_p0="basic", necro_p1="basic")
        e_az = L.make_classic_mlrs_entry(necro_p0="arcane", necro_p1="zombie")
        e_dm = L.make_classic_mlrs_entry(necro_p0="deadly", necro_p1="mounted")
        e_rf = L.make_classic_mlrs_entry(necro_p0="ranged", necro_p1="flurry")

        bank = L.RosterBank()
        pids = bank.add_mlrs_array(np.array([e_basic, e_az, e_dm, e_rf], dtype=L.MLRS_V2_DTYPE))
        pads = bank.necro_sel_pad_numpy()
        self.assertEqual(pads.shape, (len(bank), 14))
        # basic: all zeros on both sides
        np.testing.assert_array_equal(pads[pids[0, 0]], np.zeros(14, dtype=np.float32))
        np.testing.assert_array_equal(pads[pids[0, 1]], np.zeros(14, dtype=np.float32))
        # arcane (0) vs zombie (1): side=0 has used_me[0]=1, used_opp[1]=1; side=1 swaps!
        exp_az_s0 = np.zeros(14, dtype=np.float32)
        exp_az_s0[0] = 1.0
        exp_az_s0[6 + 1] = 1.0
        exp_az_s1 = np.zeros(14, dtype=np.float32)
        exp_az_s1[1] = 1.0
        exp_az_s1[6 + 0] = 1.0
        np.testing.assert_array_equal(pads[pids[1, 0]], exp_az_s0)
        np.testing.assert_array_equal(pads[pids[1, 1]], exp_az_s1)
        # deadly (2) vs mounted (5)
        self.assertEqual(float(pads[pids[2, 0], 2]), 1.0)
        self.assertEqual(float(pads[pids[2, 0], 6 + 5]), 1.0)
        self.assertEqual(float(pads[pids[2, 1], 5]), 1.0)
        self.assertEqual(float(pads[pids[2, 1], 6 + 2]), 1.0)
        # ranged (3) vs flurry (4)
        self.assertEqual(float(pads[pids[3, 0], 3]), 1.0)
        self.assertEqual(float(pads[pids[3, 0], 6 + 4]), 1.0)
        self.assertEqual(float(pads[pids[3, 1], 4]), 1.0)
        self.assertEqual(float(pads[pids[3, 1], 6 + 3]), 1.0)
        # pending bits [12:14] always 0.0 on legacy upgrade
        self.assertEqual(float(pads[:, 12:14].max()), 0.0)

        # Mixed s18 + s22 + s36 replay window across MSTA, MLA2, MLAE (memmap!) and INT8 calib
        with tempfile.TemporaryDirectory() as td:
            d18 = os.path.join(td, "gen_s18")
            d22 = os.path.join(td, "gen_s22")
            d36 = os.path.join(td, "gen_s36")
            _make_dir_versioned(d18, version_s22=False, seed=101, n_rosters=3, n_t1=8, n_t2=8, n_e=3)
            _make_dir_versioned(d22, version_s22=True, seed=102, n_rosters=4, n_t1=12, n_t2=12, n_e=3)
            _make_dir_s36(d36, seed=103, n_rosters=4, n_t1_s0=6, n_t1_s3=6, n_t2_std=6, n_t2_s3=6, n_e=3)

            b_mix = L.RosterBank()
            r1, t1_rids, _ = L.load_t1_arb([d18, d22, d36], b_mix, n_scalars=36)
            r2, kids, t2_rids = L.load_t2_arb([d18, d22, d36], b_mix, n_scalars=36)
            es, _, _ = L.ArbESet.from_dirs([d18, d22, d36], b_mix, "cpu", n_scalars=36)
            pad_tbl = b_mix.necro_sel_pad_numpy()

            self.assertEqual(r1["rscal"].shape, (32, 36))
            self.assertEqual(r2["rscal"].shape, (32, 36))
            self.assertEqual(r2["nscal"].shape, (32, 36))
            # s18 records (0..8) upgraded to s36: [18:22] == Basic, [22:36] == pad_tbl[rid] (all zeros)
            np.testing.assert_allclose(r1["rscal"][:8, 18:22], np.broadcast_to(L.LEGACY_NECRO_SCALARS, (8, 4)))
            np.testing.assert_array_equal(r1["rscal"][:8, 22:36], pad_tbl[t1_rids[:8]])
            # s22 records (8..20) upgraded to s36: [22:36] MUST match side-oriented pad_tbl[rid] (non-zero!)
            np.testing.assert_array_equal(r1["rscal"][8:20, 22:36], pad_tbl[t1_rids[8:20]])
            self.assertGreater(float(r1["rscal"][8:20, 22:34].sum()), 0.0)
            np.testing.assert_array_equal(r2["rscal"][8:20, 22:36], pad_tbl[t2_rids[8:20]])
            np.testing.assert_array_equal(r2["nscal"][8:20, 22:36], pad_tbl[t2_rids[8:20]])
            # s36 records (20..32) preserve native pending bits (sc[34] == 1.0 on stage==3!)
            self.assertTrue(np.any(r1["rscal"][20:, 34] == 1.0))
            self.assertTrue(np.any(r2["nscal"][20:, 34] == 1.0))

            # Verify ArbESet memmap `_fill_memmap` (multi-chunk gather across s18 + s22 + s36!)
            er_ids, _, _, _, er_s = es.root_board_state_cpu()
            self.assertEqual(er_s.shape, (9, 36))
            np.testing.assert_array_equal(er_s[:3, 22:36], pad_tbl[er_ids[:3]])
            np.testing.assert_array_equal(er_s[3:6, 22:36], pad_tbl[er_ids[3:6]])
            self.assertGreater(float(er_s[3:6, 22:34].sum()), 0.0)
            # Single-chunk fast path in `_fill_memmap` on s22 group
            _, _, _, _, single_s = es.root_rows_dev(torch.tensor([4], dtype=torch.int64))
            np.testing.assert_array_equal(single_s[0, 22:36].numpy(), pad_tbl[er_ids[4]])

            # Verify holdout CRC stability across s22 vs s36 (hashes rscal[:, :18] only!)
            b_22 = L.RosterBank()
            r1_22, rids_22, _ = L.load_t1_arb([d18, d22], b_22, n_scalars=22)
            m_22 = L.arb_board_state_holdout_mask(rids_22, r1_22["rboard"], r1_22["rterr"], r1_22["rreinf"], r1_22["rscal"], 7, b_22.crc_numpy())
            m_36 = L.arb_board_state_holdout_mask(t1_rids[:20], r1["rboard"][:20], r1["rterr"][:20], r1["rreinf"][:20], r1["rscal"][:20], 7, b_mix.crc_numpy())
            np.testing.assert_array_equal(m_22, m_36)

            # Verify load_t1_cal_inputs retains stage == 3 records AND upgrades s22 -> s36 with necro_sel_pad
            t0 = L.RosterT0Net().eval()
            cal_in = L.load_t1_cal_inputs(t0, [d22, d36], n_samples=100, seed=123, dev="cpu", n_scalars=36)
            self.assertEqual(cal_in["rscal"].shape, (24, 36))  # 12 from d22 + 6 s0 + 6 s3 from d36!
            self.assertTrue(np.any(cal_in["rscal"][:, 34] == 1.0))

    def test_s5_stage3_retention_holdout_metrics_and_wave1_compact_reexport(self):
        """End-to-end CPU training + fixed_holdout logging for `stage == 3` (`PickNecro`) on `s36/k73`,
        plus Wave-1 compact ONNX + `--t1-int8` verification via `reexport_arb24_fast`."""
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            with tempfile.TemporaryDirectory() as td:
                d_train = os.path.join(td, "train_s36")
                d_fho = os.path.join(td, "fho_s36")
                out_dir = os.path.join(td, "out_s36")
                reexp_dir = os.path.join(td, "reexp_s36")
                reexp_i8 = os.path.join(td, "reexp_s36_i8")
                _make_dir_s36(d_train, seed=201, n_rosters=4, n_t1_s0=14, n_t1_s3=14, n_t2_std=14, n_t2_s3=14, n_e=4)
                _make_dir_s36(d_fho, seed=202, n_rosters=3, n_t1_s0=8, n_t1_s3=8, n_t2_std=8, n_t2_s3=8, n_e=2)

                old_argv = sys.argv
                try:
                    sys.argv = [
                        "minions_lattice_learner.py",
                        "--arb-roster", "--adv-necro-sel", "--lview", "--lview-v2",
                        "--gpool", "--gpool-se", "--kid-move-gather", "--t1-node",
                        "--t1-arch", "pos:128x1", "--arch", "24x1",
                        "--energy-arch", "conv3x3_pool",
                        "--data", d_train,
                        "--fixed-holdout-dir", d_fho,
                        "--epochs", "0.2", "--batch", "8", "--t1-batch", "8", "--energy-batch", "2",
                        "--holdout-every", "2", "--bn-recal", "0", "--energy-bn-recal", "0",
                        "--seed", "7",
                        "--out", out_dir,
                    ]
                    L.main()
                finally:
                    sys.argv = old_argv

                with open(os.path.join(out_dir, "meta.json")) as f:
                    meta = json.load(f)
                with open(os.path.join(out_dir, "lattice.json")) as f:
                    lat = json.load(f)
                self.assertEqual(meta["n_global_scalars"], 36)
                self.assertEqual(meta["lv_slots"], 73)
                self.assertTrue(meta["per_side_necro"])
                self.assertTrue(meta["adv_necro_sel"])
                self.assertEqual(lat["n_global_scalars"], 36)
                self.assertEqual(lat["lv_slots"], 73)
                self.assertTrue(lat["adv_necro_sel"])
                self.assertTrue(lat["arb_compact"])
                self.assertTrue(lat["split_ehead"])
                # S5: all 28 T1 records (14 stage=0 + 14 stage=3) MUST be retained!
                self.assertEqual(meta["t1_records"], 28)
                for h_key in ("holdout", "fixed_holdout"):
                    h = meta[h_key]
                    self.assertGreater(h.get("pick_necro_t1_n", 0), 0, f"missing pick_necro_t1_n in {h_key}")
                    self.assertIn("pick_necro_t1_excess", h)
                    self.assertIn("pick_necro_t1_mse", h)
                    self.assertGreater(h.get("pick_necro_t2_n", 0), 0, f"missing pick_necro_t2_n in {h_key}")
                    self.assertIn("pick_necro_prior", h)
                    self.assertIn("pick_necro_prior_excess", h)
                    self.assertIn("pick_necro_value_excess", h)
                    self.assertIn("pick_necro_node_excess", h)

                # Verify reexport_arb24_fast Wave-1 compact + ORT parity AND --t1-int8 on s36/k73
                res_re = R.reexport_dir(out_dir, dst_dir=reexp_dir, verify=True, seed=77)
                for k in ("t0_ctx", "t0_slot", "v1", "logit", "value", "v2", "energy"):
                    self.assertLess(res_re["pt"][k], 1e-5)
                res_i8 = R.reexport_dir(out_dir, dst_dir=reexp_i8, verify=True, t1_int8=True, cal_data=d_train, cal_samples=16)
                self.assertEqual(res_i8["t1_int8_acc"]["n_qdq_convs"], 2)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    def test_upgrade_necro_sel_synthetic_and_opt_seeding(self):
        """Verify upgrade_necro_sel.py (`s22/k67 -> s36/k73`) across BN+gpool_se+move_gather AND
        Affine+hex_planes+vhead_res+kid_adv:
        - Exact 4 widened weights (`net1.stem.0.weight`, `t2.inp.0.weight`, `t2.kid.weight`, `t2.kid.bias`),
          `t0.pt` bit-identical, all other weights bit-identical, `src` untouched.
        - Exact `opt.pt` moment surgery & seeding, step & `bn_stats_crc` preserved.
        - PyTorch FP64 < 1e-12, PyTorch FP32 <= 1e-6, PickNecro policy=0.0 & value=TARGET_STAY,
          Wave-1 compact ONNX ORT CPU parity, `opt.pt` warm-load + 1 AdamW step.
        - Safety guards."""
        orig_norm, orig_gp, orig_se = SL.NORM, SL.GPOOL, SL.GPOOL_SE
        try:
            configs = [
                dict(
                    norm="bn", gpool=True, gpool_se=True, hex_planes=False,
                    kid_move_gather=True, vhead_res=False, kid_adv=False, t1_node=True, t1_trunk=False,
                ),
                dict(
                    norm="affine", gpool=True, gpool_se=False, hex_planes=True,
                    kid_move_gather=False, vhead_res=True, kid_adv=True, t1_node=False, t1_trunk=True,
                ),
            ]
            for ci, cfg in enumerate(configs):
                torch.manual_seed(1400 + ci)
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = cfg["norm"], cfg["gpool"], cfg["gpool_se"]
                t0 = L.RosterT0Net(d_unit=15)
                n1 = L.PosNetArb(
                    32, 2, hex_planes=cfg["hex_planes"], d_unit=15,
                    n_global_scalars=22, per_side_necro=True,
                )
                tr = L.TrunkArb(n1)
                t2 = L.T2NetArb(
                    32, 24, 2, lview=True, energy_arch="conv3x3_pool",
                    vhead_res=cfg["vhead_res"], kid_move_gather=cfg["kid_move_gather"],
                    kid_adv=cfg["kid_adv"], d_unit=15, n_global_scalars=22, per_side_necro=True, lv_slots=67,
                )
                with torch.no_grad():
                    n1.t0_film.weight.normal_(0.0, 0.05)
                    t2.ctx_to_inp.weight.normal_(0.0, 0.05)
                    t2.spawn_gather.stat_q.weight.normal_(0.0, 0.05)
                    t2.spawn_gather.q_proj.weight.normal_(0.0, 0.05)
                    t2.kid.weight.normal_(0.0, 0.05)
                    t2.kid.bias.normal_(0.0, 0.05)

                main_named = (
                    [(f"t0.{n}", p) for n, p in t0.named_parameters()]
                    + [(f"t2.{n}", p) for n, p in t2.named_parameters()]
                    + [(f"net1.{n}", p) for n, p in n1.named_parameters()]
                )
                groups, gnames, gshapes, _ = L._build_opt_groups([("main", main_named, 1e-3)], 1e-4, True)
                opt = torch.optim.AdamW(groups, lr=1e-3, weight_decay=1e-4)
                rng = np.random.default_rng(1500 + ci)
                case = UNS._build_verify_batch(rng, batch=2, d_unit=15)
                for _ in range(2):
                    opt.zero_grad()
                    ctx, slot = t0(torch.from_numpy(case["roster_static"]))
                    h, b_p, rstat = tr.forward_trunk_with_base(
                        torch.from_numpy(case["rboard"]), torch.from_numpy(case["rterr"]),
                        torch.from_numpy(case["rscal_22"]), torch.from_numpy(case["rreinf"]),
                        torch.from_numpy(case["rtbl"]), ctx, rnecro=torch.from_numpy(case["rnecro"]),
                    )
                    v_n, v_p = t2.forward_root_from_base(
                        h, b_p, rstat, torch.from_numpy(case["rscal_22"]), torch.from_numpy(case["rreinf"]), ctx
                    )
                    lg, vl, v2, ex = t2(
                        h, torch.from_numpy(case["rboard"]), torch.from_numpy(case["rterr"]),
                        torch.from_numpy(case["rtbl"]), ctx, slot,
                        torch.from_numpy(case["nfinal"]), torch.from_numpy(case["nflags"]),
                        torch.from_numpy(case["nreinf"]), torch.from_numpy(case["nscal_22"]),
                        rnecro=torch.from_numpy(case["rnecro"]),
                    )
                    (v_n.pow(2).mean() + v_p.pow(2).mean() + lg.pow(2).mean() + vl.pow(2).mean() + v2.pow(2).mean() + ex.pow(2).mean()).backward()
                    opt.step()

                t0.eval()
                n1.eval()
                t2.eval()
                opt_compat = L._opt_compat_dict(
                    gnames, gshapes, 1e-3, 1e-4, True, True, [1.0, 1.0, 1.0], False, False,
                    L._bn_stats_crc(n1, t2, t0),
                )

                with tempfile.TemporaryDirectory() as td:
                    src = os.path.join(td, "src_s22")
                    dst = os.path.join(td, "dst_s36")
                    os.makedirs(src)
                    torch.save(t0.state_dict(), os.path.join(src, "t0.pt"))
                    torch.save(n1.state_dict(), os.path.join(src, "net.pt"))
                    torch.save(t2.state_dict(), os.path.join(src, "t2.pt"))
                    torch.save({"compat": opt_compat, "state_dict": opt.state_dict()}, os.path.join(src, "opt.pt"))
                    L.export_onnx_arb(t0, tr, t2, src, dev="cpu", t1_node=cfg["t1_node"], t1_trunk=cfg["t1_trunk"], folded=True, compact=True, split_ehead=True)
                    with open(os.path.join(src, "meta.json"), "w") as f:
                        json.dump({
                            "arb_roster": True, "d_unit": 15, "d_unit_pad": 16,
                            "n_global_scalars": 22, "lv_slots": 67, "per_side_necro": True,
                            "t1_arch": "pos:32x2", "arch": "24x2",
                            "norm": cfg["norm"], "gpool": cfg["gpool"], "gpool_se": cfg["gpool_se"],
                            "hex_planes": cfg["hex_planes"], "kid_move_gather": cfg["kid_move_gather"],
                            "vhead_res": cfg["vhead_res"], "kid_adv": cfg["kid_adv"],
                            "energy_arch": "conv3x3_pool", "t1_node": cfg["t1_node"], "t1_trunk": cfg["t1_trunk"],
                        }, f)

                    def _sha(path):
                        with open(path, "rb") as fh:
                            return hashlib.sha256(fh.read()).hexdigest()

                    src_hashes = {
                        fn: _sha(os.path.join(src, fn))
                        for fn in ("t0.pt", "net.pt", "t2.pt", "opt.pt", "meta.json", "lattice.json")
                    }

                    res = UNS.upgrade_dir(src, dst, overwrite=False, verify=True, seed=3030 + ci)
                    self.assertEqual(len(res["widened_params"]), 4)
                    self.assertEqual(len(res["widened_opt"]), 4)
                    self.assertTrue(res["verify"]["opt"]["warm_loaded"])

                    # Verify src untouched
                    for fn, h0 in src_hashes.items():
                        self.assertEqual(h0, _sha(os.path.join(src, fn)))

                    # Verify exact opt.pt surgery on all 4 tensors
                    old_opt_p = torch.load(os.path.join(src, "opt.pt"), map_location="cpu", weights_only=False)
                    new_opt_p = torch.load(os.path.join(dst, "opt.pt"), map_location="cpu", weights_only=False)
                    for name, _osh, _nsh, pid, sp in res["widened_opt"]:
                        st_old = old_opt_p["state_dict"]["state"][pid]
                        st_new = new_opt_p["state_dict"]["state"][pid]
                        self.assertEqual(float(st_new["step"]), float(st_old["step"]))
                        if sp["kind"] == "insert_cols":
                            ins, seed_i = sp["insert_idx"], sp["seed_idx"]
                            self.assertEqual(float(st_new["exp_avg"][:, ins : ins + 14].abs().max()), 0.0)
                            for j in range(14):
                                torch.testing.assert_close(
                                    st_new["exp_avg_sq"][:, ins + j],
                                    st_old["exp_avg_sq"][:, seed_i],
                                    atol=0.0, rtol=0.0,
                                )
                        else:
                            self.assertEqual(float(st_new["exp_avg"][67:73].abs().max()), 0.0)
                            self.assertEqual(float(st_new["exp_avg"][140:146].abs().max()), 0.0)
                            for j in range(6):
                                torch.testing.assert_close(st_new["exp_avg_sq"][67 + j], st_old["exp_avg_sq"][0], atol=0.0, rtol=0.0)
                                torch.testing.assert_close(st_new["exp_avg_sq"][140 + j], st_old["exp_avg_sq"][67], atol=0.0, rtol=0.0)

                    # Verify metadata in dst
                    with open(os.path.join(dst, "meta.json")) as f:
                        dm = json.load(f)
                    with open(os.path.join(dst, "lattice.json")) as f:
                        dl = json.load(f)
                    self.assertEqual(dm["n_global_scalars"], 36)
                    self.assertEqual(dm["lv_slots"], 73)
                    self.assertTrue(dm["per_side_necro"])
                    self.assertTrue(dm["adv_necro_sel"])
                    self.assertEqual(dl["n_global_scalars"], 36)
                    self.assertEqual(dl["lv_slots"], 73)
                    self.assertTrue(dl["adv_necro_sel"])
                    self.assertTrue(dl["arb_compact"])
                    self.assertTrue(dl["split_ehead"])

                    # Safety guards
                    with self.assertRaises(FileExistsError):
                        UNS.upgrade_dir(src, dst, overwrite=False, verify=False)
                    with self.assertRaises(ValueError):
                        UNS.upgrade_dir(src, src, overwrite=True, verify=False)
                    with self.assertRaises(ValueError):
                        UNS.upgrade_dir(dst, os.path.join(td, "dst2"), overwrite=False, verify=False)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = orig_norm, orig_gp, orig_se


if __name__ == "__main__":
    unittest.main(verbosity=2)
