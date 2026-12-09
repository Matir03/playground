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
                    # Hot tier2.onnx ALWAYS has the exact 17 inputs (ZERO new tensor inputs for s22!)
                    self.assertEqual(len(m2.graph.input), 17)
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
                    L.export_onnx_arb(t0, tr, t2, src, dev="cpu", t1_node=cfg["t1_node"], t1_trunk=cfg["t1_trunk"], folded=True)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
