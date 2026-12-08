#!/usr/bin/env python3
"""Comprehensive CPU-only test suite for Arbitrary Units / 24-Slot Variable Roster + T0 -> T1 -> T2 (`arb24`).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""` forced before importing torch/onnxruntime).
Run with:
  CUDA_VISIBLE_DEVICES="" MINIONS_N=10 python3 python/test_arb24.py
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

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
import upgrade_to_arb24 as U  # noqa: E402


def _find_net_dir(name):
    cands = [
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), f"data/models/minions/board10/nets/{name}"),
        f"/home/matir/playground/data/models/minions/board10/nets/{name}",
    ]
    for c in cands:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "net.pt")) and os.path.exists(os.path.join(c, "t2.pt")):
            return c
    return None


def _find_gen532_dir():
    return _find_net_dir("gen532")


def _find_gen557_dir():
    d = _find_net_dir("gen557")
    if d and os.path.exists(os.path.join(d, "t0.pt")):
        return d
    return None


def _make_random_mlrs_entry(rng, k=6):
    entry = np.zeros(1, dtype=L.MLRS_DTYPE)[0]
    chosen = rng.choice(L.MAX_ROSTER_SLOTS, size=k, replace=False)
    av0 = 1 << 1  # Zombie always buyable
    av1 = 1 << 1
    for idx, s in enumerate(chosen):
        is_uns = bool(rng.random() < 0.15)
        atk = 0 if is_uns else int(rng.integers(1, 12))
        dfn = int(rng.integers(1, 12))
        spd = int(rng.integers(1, 4))
        rn = int(rng.integers(1, 4))
        cost = int(rng.integers(2, 10))
        reb = int(rng.integers(0, cost))
        fl = L.UNIT_FLAG_OCCUPIED
        if is_uns:
            fl |= L.UNIT_FLAG_UNSUMMON
        if rng.random() < 0.25:
            fl |= L.UNIT_FLAG_LUMBERING
        if rng.random() < 0.35:
            fl |= L.UNIT_FLAG_FLYING
        if rng.random() < 0.35:
            fl |= L.UNIT_FLAG_PERSISTENT
        if rng.random() < 0.25:
            fl |= L.UNIT_FLAG_SPAWN
        entry["slots"][s] = (atk, dfn, spd, rn, cost, reb, fl, 0)
        # Asymmetric availability across P0 / P1
        if idx < 2 or rng.random() < 0.7:
            av0 |= 1 << (2 + int(s))
        if idx >= k - 2 or rng.random() < 0.7:
            av1 |= 1 << (2 + int(s))
    entry["avail"][0] = av0
    entry["avail"][1] = av1
    return entry


def _make_synthetic_arb_dir(out_dir, seed=0, n_rosters=4, n_t1=40, n_t2=40, n_e_groups=12):
    rng = np.random.default_rng(seed)
    rosters = np.empty(n_rosters, dtype=L.MLRS_DTYPE)
    rosters[0] = L.make_classic_mlrs_entry((0, 1, 2, 3))
    for i in range(1, n_rosters):
        rosters[i] = _make_random_mlrs_entry(rng, k=int(rng.integers(4, 10)))

    # --- T1 (`MSTA`) ---
    t1_recs = np.zeros(n_t1, dtype=L.MSTA_DTYPE)
    for i in range(n_t1):
        t1_recs[i]["roster_idx"] = i % n_rosters
        t1_recs[i]["side"] = i & 1
        t1_recs[i]["stage"] = 0
        t1_recs[i]["visits"] = int(rng.integers(20, 800))
        t1_recs[i]["turn"] = int(rng.integers(0, 20))
        t1_recs[i]["outcome"] = int(rng.choice([1, 2, 3])) | (int(rng.integers(1, 10)) << 2)
        t1_recs[i]["target"] = float(rng.uniform(0.1, 0.9))
        t1_recs[i]["prior"] = float(rng.uniform(0.1, 0.9))
        t1_recs[i]["rscal"] = rng.uniform(0.0, 1.0, size=L.N_GLOBAL_SCALARS).astype(np.float32)
        t1_recs[i]["rscal"][9:12] = 0.0
        t1_recs[i]["rboard"][0] = 1
        t1_recs[i]["rboard"][99] = 27
        t1_recs[i]["rboard"][10] = 2
        t1_recs[i]["rboard"][20] = 3 + int(rng.integers(0, L.MAX_ROSTER_SLOTS))
        t1_recs[i]["rterr"][5] = 1
        t1_recs[i]["rterr"][15] = 2
        t1_recs[i]["rreinf"][int(rng.integers(0, L.MAX_ROSTER_SLOTS)), 0] = int(rng.integers(0, 3))
        t1_recs[i]["rreinf"][int(rng.integers(0, L.MAX_ROSTER_SLOTS)), 1] = int(rng.integers(0, 3))
    L.write_msta(os.path.join(out_dir, "t1", "chunk_0000.bin"), t1_recs)
    L.write_mlrs(os.path.join(out_dir, "t1", "chunk_0000.rosters"), rosters)

    # --- T2 (`MLA2` + `.kids`) ---
    t2_recs = np.zeros(n_t2, dtype=L.MLA2_DTYPE)
    kids_list = []
    for i in range(n_t2):
        stage = i % 3
        t2_recs[i]["roster_idx"] = i % n_rosters
        t2_recs[i]["side"] = i & 1
        t2_recs[i]["stage"] = stage
        t2_recs[i]["sink"] = 1
        t2_recs[i]["turn"] = int(rng.integers(0, 20))
        t2_recs[i]["n"] = float(rng.integers(10, 200))
        t2_recs[i]["q"] = float(rng.uniform(0.1, 0.9))
        t2_recs[i]["rscal"] = rng.uniform(0.0, 1.0, size=L.N_GLOBAL_SCALARS).astype(np.float32)
        t2_recs[i]["rscal"][9:12] = 0.0
        t2_recs[i]["nscal"] = t2_recs[i]["rscal"].copy()
        t2_recs[i]["nscal"][9] = 1.0 if stage == 1 else 0.0
        t2_recs[i]["nscal"][10] = 1.0 if stage == 2 else 0.0
        t2_recs[i]["rboard"][0] = 1
        t2_recs[i]["rboard"][99] = 27
        t2_recs[i]["rboard"][11] = 3 + (i % L.MAX_ROSTER_SLOTS)
        t2_recs[i]["rterr"][7] = 1
        t2_recs[i]["nfinal"][12] = 3 + (i % L.MAX_ROSTER_SLOTS)
        t2_recs[i]["nflags"][11] = L.NFLAG_DECIDED
        t2_recs[i]["nflags"][12] = L.NFLAG_SPAWNED
        t2_recs[i]["rreinf"][i % L.MAX_ROSTER_SLOTS, 0] = 1
        t2_recs[i]["nreinf"][(i + 1) % L.MAX_ROSTER_SLOTS, 1] = 2
        if stage == 0:
            slots = [0, 1, 2]
            cell = 99
        elif stage == 1:
            slots = [3, 4, 5, L.LV_EXILE_SLOT_ARB]
            cell = 11
        else:
            slots = [40, 41, 42 + (i % L.MAX_ROSTER_SLOTS), 42 + ((i + 5) % L.MAX_ROSTER_SLOTS)]
            cell = 13
        t2_recs[i]["kids"] = len(slots)
        for s in slots:
            k = np.zeros(1, dtype=L.KID_DTYPE)[0]
            k["cell"] = cell
            k["slot"] = s
            k["n"] = float(rng.integers(1, 50))
            k["q"] = float(rng.uniform(0.1, 0.9))
            kids_list.append(k)
    kids_arr = np.array(kids_list, dtype=L.KID_DTYPE)
    L.write_mla2(os.path.join(out_dir, "t2", "chunk_0000.bin"), t2_recs, kids_arr)
    L.write_mlrs(os.path.join(out_dir, "t2", "chunk_0000.rosters"), rosters)

    # --- T1E (`MLAE`) ---
    e_rows = []
    for g in range(n_e_groups):
        ridx = g % n_rosters
        side = g & 1
        root = np.zeros(1, dtype=L.MLAE_DTYPE)[0]
        root["kind"] = 0
        root["side"] = side
        root["roster_idx"] = ridx
        root["visits"] = 100.0
        root["q"] = 0.5
        root["sv"] = np.nan
        root["prior"] = 1.0
        root["scal"] = rng.uniform(0.0, 1.0, size=L.N_GLOBAL_SCALARS).astype(np.float32)
        root["scal"][9:12] = 0.0
        root["c0"][0] = 1
        root["c0"][99] = 27
        root["c1"][5] = 1
        root["reinf"][g % L.MAX_ROSTER_SLOTS, 0] = 1
        e_rows.append(root)
        # 6 children per group: 4 verified (sharing fate patterns so within_fate activates) + 2 bad unverified
        for ci in range(6):
            ch = np.zeros(1, dtype=L.MLAE_DTYPE)[0]
            ch["kind"] = 1
            ch["side"] = side
            ch["roster_idx"] = ridx
            ch["visits"] = float(10 - ci) if ci < 4 else 1.0
            ch["q"] = float(0.8 - 0.12 * ci)
            ch["sv"] = float(0.75 - 0.1 * ci)
            ch["prior"] = 1.0 / 6.0
            ch["scal"] = root["scal"].copy()
            ch["c0"][10 + ci] = 2
            # Same enemy fate on cell 99 for pairs (0,1) and (2,3) -> triggers within_fate loss
            ch["c1"][99] = L.NFLAG_KILL if (ci < 2) else L.NFLAG_STAY
            ch["reinf"][g % L.MAX_ROSTER_SLOTS, 0] = ci % 2
            e_rows.append(ch)
    L.write_mlae(os.path.join(out_dir, "t1e", "chunk_0000.bin"), np.array(e_rows, dtype=L.MLAE_DTYPE))
    L.write_mlrs(os.path.join(out_dir, "t1e", "chunk_0000.rosters"), rosters)
    return rosters


class TestArb24(unittest.TestCase):
    def test_roster_t0_non_equivariance_grad_flow_and_no_decay(self):
        torch.manual_seed(0)
        t0 = L.RosterT0Net()
        # slot_pos & pos_bias start at exact 0.0; linear weights are standard O(1) (non-zero!)
        self.assertEqual(float(t0.slot_pos.abs().max()), 0.0)
        for blk in t0.blocks:
            self.assertEqual(float(blk.pos_bias.abs().max()), 0.0)
        self.assertGreater(float(t0.in_proj.weight.abs().max()), 0.05)

        rng = np.random.default_rng(42)
        e = _make_random_mlrs_entry(rng, k=8)
        rs0 = torch.from_numpy(L.mlrs_entry_to_roster_static(e, 0)).unsqueeze(0)  # [1, 24, 15]
        # Permute slots
        perm = torch.randperm(L.MAX_ROSTER_SLOTS)
        rs1 = rs0[:, perm, :]
        ctx0, slot0 = t0(rs0)
        ctx1, slot1 = t0(rs1)
        # Standard O(1) output magnitude
        self.assertGreater(float(ctx0.abs().mean()), 0.01)
        self.assertGreater(float(slot0.abs().mean()), 0.01)
        # Order-preserving flatten in t0_ctx breaks permutation equivariance immediately!
        self.assertGreater(float((ctx0 - ctx1).abs().max()), 1e-3)
        # Because slot_pos == 0 and pos_bias == 0 at init, t0_slot starts equivariant
        self.assertLess(float((slot0[:, perm, :] - slot1).abs().max()), 1e-5)

        # Backprop a loss depending on both t0_ctx and t0_slot -> slot_pos & pos_bias MUST receive non-zero grads!
        loss = (ctx0.pow(2).sum() + (slot0 * torch.arange(1, 25, dtype=torch.float32).view(1, 24, 1)).sum())
        loss.backward()
        self.assertIsNotNone(t0.slot_pos.grad)
        self.assertGreater(float(t0.slot_pos.grad.abs().max()), 1e-5)
        for bi, blk in enumerate(t0.blocks):
            self.assertIsNotNone(blk.pos_bias.grad, f"block {bi} pos_bias.grad is None")
            self.assertGreater(float(blk.pos_bias.grad.abs().max()), 1e-6)

        # After one step updating slot_pos & pos_bias, t0_slot also breaks permutation equivariance!
        with torch.no_grad():
            t0.slot_pos.add_(t0.slot_pos.grad * 0.5)
            for blk in t0.blocks:
                blk.pos_bias.add_(blk.pos_bias.grad * 0.5)
        _, slot0_after = t0(rs0)
        _, slot1_after = t0(rs1)
        self.assertGreater(float((slot0_after[:, perm, :] - slot1_after).abs().max()), 1e-3)

        # Verify --adam-no-decay-1d excludes 3D slot_pos & pos_bias from weight decay
        named = [(f"t0.{n}", p) for n, p in t0.named_parameters()]
        groups, gnames, _, _ = L._build_opt_groups([("main", named, 1e-3)], wd=1e-4, no_decay_1d=True)
        self.assertEqual(len(groups), 2)
        dec_names, nodec_names = set(gnames[0]), set(gnames[1])
        self.assertEqual(groups[0]["weight_decay"], 1e-4)
        self.assertEqual(groups[1]["weight_decay"], 0.0)
        self.assertIn("t0.slot_pos", nodec_names)
        self.assertIn("t0.blocks.0.pos_bias", nodec_names)
        self.assertIn("t0.blocks.1.pos_bias", nodec_names)
        self.assertNotIn("t0.slot_pos", dec_names)
        self.assertIn("t0.in_proj.weight", dec_names)

    def test_step1_and_step2_joint_grad_flow_no_dead_saddle(self):
        """Verify zero-init receiving projections wake on step 1 and feed clean non-zero gradients
        into T0Net (incl. slot_pos & pos_bias), rreinf_proj, reinf_proj, and SpawnGather on step 2."""
        torch.manual_seed(7)
        t0 = L.RosterT0Net()
        n1 = L.PosNetArb(32, 2)
        tr = L.TrunkArb(n1)
        t2 = L.T2NetArb(32, 24, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True)
        opt = torch.optim.AdamW(list(t0.parameters()) + list(n1.parameters()) + list(t2.parameters()), lr=1e-2)

        with tempfile.TemporaryDirectory() as td:
            _make_synthetic_arb_dir(td, seed=3, n_rosters=3, n_t1=16, n_t2=16, n_e_groups=6)
            bank = L.RosterBank()
            recs, kids, rids = L.load_t2_arb([td], bank)
            r1, t1_rids, _ = L.load_t1_arb([td], bank)
            es, _, _ = L.ArbESet.from_dirs([td], bank, "cpu")
            bank.to_device("cpu")
            ds = L.ArbT2Set(recs, kids, rids, bank, "cpu")
            xs1 = L.ArbT1Set(r1, t1_rids, bank, "cpu")
            ys1 = torch.from_numpy(r1["target"].astype(np.float32))
            idx2 = torch.arange(ds.n)
            idx1 = torch.arange(xs1.n)
            g_e = torch.arange(es.n)

            for step in range(2):
                opt.zero_grad()
                lp, lv, ln, _ = L.losses_arb(t0, tr, t2, ds, idx2, grad_trunk=True)
                rb, rt, rs, rr, rtbl, rt0_ctx = xs1.batch_inputs(t0, idx1)
                h1, b28, rstat = tr.forward_trunk_with_base(rb, rt, rs, rr, rtbl, rt0_ctx)
                v_node, _ = t2.forward_root_from_base(h1, b28, rstat, rs, rr, rt0_ctx)
                l1 = L.vloss(v_node, ys1)
                le, _ = L.energy_loss_arb(t0, tr, t2, es, g_e, grad_trunk=True, detach_body=False)
                loss = lp + lv + ln + l1 + le
                loss.backward()
                if step == 0:
                    # Step 1: all zero-init receivers MUST already get non-zero gradients
                    self.assertGreater(float(n1.t0_film.weight.grad.abs().max()), 0.0)
                    self.assertGreater(float(t2.ctx_to_inp.weight.grad.abs().max()), 0.0)
                    self.assertGreater(float(t2.spawn_gather.q_proj.weight.grad.abs().max()), 0.0)
                    self.assertGreater(float(t2.spawn_gather.b_proj.weight.grad.abs().max()), 0.0)
                else:
                    # Step 2: ALL three nets (T0 incl. slot_pos/pos_bias, PosNetArb incl. rreinf_proj, T2NetArb) get non-zero grads!
                    self.assertGreater(float(t0.in_proj.weight.grad.abs().max()), 0.0)
                    self.assertGreater(float(t0.slot_pos.grad.abs().max()), 0.0)
                    self.assertGreater(float(t0.blocks[0].pos_bias.grad.abs().max()), 0.0)
                    self.assertGreater(float(t0.blocks[1].pos_bias.grad.abs().max()), 0.0)
                    self.assertGreater(float(n1.rreinf_proj.weight.grad.abs().max()), 0.0)
                    self.assertGreater(float(t2.reinf_proj.weight.grad.abs().max()), 0.0)
                    self.assertGreater(float(t2.spawn_gather.slot_fc.weight.grad.abs().max()), 0.0)
                    self.assertGreater(float(t2.spawn_gather.k_proj.weight.grad.abs().max()), 0.0)
                opt.step()

    def test_cli_train_swa_opt_reload_and_t0_autodiscovery(self):
        """End-to-end CLI test: gen1 trains with SWA + pairwise_ver + within_fate + BN recal -> saves t0.pt/opt.pt/onnx;
        gen2 passes ONLY --t1/--init/--opt-init (NO --t0, NO --arb-roster) -> auto-detects arb24, auto-discovers t0.pt,
        and warm-loads opt.pt (`opt_warm_loaded: true`)!"""
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minions_lattice_learner.py")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["MINIONS_N"] = "10"

        with tempfile.TemporaryDirectory() as td:
            data_dir = os.path.join(td, "data_gen0")
            _make_synthetic_arb_dir(data_dir, seed=11, n_rosters=4, n_t1=48, n_t2=48, n_e_groups=16)
            out1 = os.path.join(td, "net_gen1")
            out2 = os.path.join(td, "net_gen2")

            cmd1 = [
                sys.executable, script,
                "--arb-roster",
                "--data", data_dir,
                "--t1-arch", "pos:32x2",
                "--arch", "24x2",
                "--lview", "--t1-node", "--gpool", "--gpool-se", "--kid-move-gather",
                "--energy-arch", "conv3x3_pool",
                "--energy-target", "pairwise_ver",
                "--energy-within-fate-weight", "0.3",
                "--energy-detach",
                "--swa-start", "0.5",
                "--adam-no-decay-1d",
                "--hash-holdout", "--holdout-every", "4",
                "--batch", "8", "--t1-batch", "8", "--energy-batch", "4",
                "--epochs", "1.0",
                "--bn-recal", "2", "--energy-bn-recal", "2",
                "--out", out1,
            ]
            r1 = subprocess.run(cmd1, env=env, capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, f"gen1 failed:\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}")
            for fn in ("t0.pt", "net.pt", "t2.pt", "opt.pt", "t0.onnx", "tier1.onnx", "tier2.onnx", "lattice.json", "meta.json"):
                self.assertTrue(os.path.exists(os.path.join(out1, fn)), f"missing {fn} in {out1}")
            with open(os.path.join(out1, "lattice.json")) as f:
                lat1 = json.load(f)
            self.assertTrue(lat1["arb_roster"])
            self.assertTrue(lat1["arb_folded"])
            self.assertEqual(lat1["c_hs"], 24)
            self.assertEqual(lat1["d_unit_pad"], 16)
            self.assertEqual(lat1["lv_slots"], 67)
            self.assertEqual(lat1["n_global_scalars"], 18)
            self.assertEqual(lat1["d_unit"], 13)
            self.assertEqual(lat1["max_roster_slots"], 24)
            self.assertEqual(lat1["max_kids"], 2048)

            # gen2: omit --t0 and --arb-roster; verify auto-detection, auto-discovery of t0.pt, and warm opt.pt load!
            cmd2 = [
                sys.executable, script,
                "--data", data_dir,
                "--t1", os.path.join(out1, "net.pt"),
                "--init", os.path.join(out1, "t2.pt"),
                "--opt-init", os.path.join(out1, "opt.pt"),
                "--t1-arch", "pos:32x2",
                "--arch", "24x2",
                "--lview", "--t1-node",
                "--energy-arch", "conv3x3_pool",
                "--energy-target", "pairwise_ver",
                "--energy-within-fate-weight", "0.3",
                "--energy-detach",
                "--swa-start", "0.5",
                "--adam-no-decay-1d",
                "--hash-holdout", "--holdout-every", "4",
                "--batch", "8", "--t1-batch", "8", "--energy-batch", "4",
                "--epochs", "0.5",
                "--bn-recal", "2", "--energy-bn-recal", "2",
                "--out", out2,
            ]
            r2 = subprocess.run(cmd2, env=env, capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, f"gen2 failed:\nSTDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}")
            with open(os.path.join(out2, "meta.json")) as f:
                meta2 = json.load(f)
            self.assertTrue(meta2["arb_roster"])
            self.assertEqual(os.path.abspath(meta2["t0"]), os.path.abspath(os.path.join(out1, "t0.pt")))
            self.assertTrue(meta2["opt_warm_loaded"], f"opt.pt failed to warm-load:\n{r2.stdout}")

    def test_binary_roundtrip_and_int32_multi_chunk_remapping(self):
        self.assertEqual(L.MLRS_REC_BYTES, 200)
        self.assertEqual(L.MSTA_REC_BYTES, 340)
        self.assertEqual(L.MLA2_REC_BYTES, 660)
        self.assertEqual(L.MLAE_REC_BYTES, 340)

        with tempfile.TemporaryDirectory() as td:
            d0 = os.path.join(td, "g0")
            d1 = os.path.join(td, "g1")
            r0 = _make_synthetic_arb_dir(d0, seed=101, n_rosters=5, n_t1=10, n_t2=10, n_e_groups=4)
            r1 = _make_synthetic_arb_dir(d1, seed=202, n_rosters=5, n_t1=10, n_t2=10, n_e_groups=4)

            bank = L.RosterBank()
            t1_recs, t1_rids, nf1 = L.load_t1_arb([d0, d1], bank)
            t2_recs, t2_kids, t2_rids = L.load_t2_arb([d0, d1], bank)
            es, _, _ = L.ArbESet.from_dirs([d0, d1], bank, "cpu")

            self.assertEqual(nf1, 2)
            self.assertEqual(len(t1_recs), 20)
            self.assertEqual(len(t2_recs), 20)
            self.assertEqual(es.n, 8)
            self.assertEqual(t1_rids.dtype, np.int32)
            self.assertEqual(t2_rids.dtype, np.int32)
            self.assertEqual(es.rids_cpu.dtype, torch.int32)
            # Both chunks share classic entry 0 -> deduplicated (2 oriented entries instead of 4),
            # while 4+4 random entries x 2 sides = 16 -> total 18 unique oriented rosters!
            self.assertEqual(len(bank), 2 + 8 * 2)

            # Verify side=0 vs side=1 correctly swaps can_buy_me / can_buy_opp on asymmetric roster
            stat_np = bank.static_numpy()
            pair_d0 = bank.add_mlrs_array(r0)
            for idx in range(1, len(r0)):
                s0 = stat_np[pair_d0[idx, 0]]
                s1 = stat_np[pair_d0[idx, 1]]
                np.testing.assert_array_equal(s0[:, :13], s1[:, :13])
                np.testing.assert_array_equal(s0[:, 13], s1[:, 14])
                np.testing.assert_array_equal(s0[:, 14], s1[:, 13])

            # Verify hash holdout invariance to directory order (d0, d1) vs (d1, d0)
            m_01 = L.arb_board_state_holdout_mask(t1_rids, t1_recs["rboard"], t1_recs["rterr"], t1_recs["rreinf"], t1_recs["rscal"], 5, bank.crc_numpy())
            bank_rev = L.RosterBank()
            t1_rev, rids_rev, _ = L.load_t1_arb([d1, d0], bank_rev)
            m_10 = L.arb_board_state_holdout_mask(rids_rev, t1_rev["rboard"], t1_rev["rterr"], t1_rev["rreinf"], t1_rev["rscal"], 5, bank_rev.crc_numpy())
            np.testing.assert_array_equal(m_01[:10], m_10[10:])
            np.testing.assert_array_equal(m_01[10:], m_10[:10])

            # Verify int32 global roster IDs handle >65,535 (>u16 max) without overflow!
            big_bank = L.RosterBank()
            big_bank._static_list = [np.zeros((24, 15), dtype=np.float32)] * 70000
            big_bank._crc_list = [0] * 70000
            pids = big_bank.add_mlrs_array(r1[:2])
            self.assertEqual(pids.dtype, np.int32)
            self.assertGreaterEqual(int(pids.min()), 70000)

    def test_lview_fates_key_arb24_vs_legacy(self):
        # Legacy 26-plane tensor: fates live at planes 13..16
        p26 = torch.zeros(2, SL.SPARSE_PLANES, SL.N, SL.N)
        p26[0, 13, 0, 0] = 1.0  # stay -> bit 0 = 1
        p26[0, 14, 0, 1] = 1.0  # kill -> bit 1 = 2
        p26[1, 15, 2, 3] = 1.0  # unsummon -> bit 2 = 4
        fk26 = L._lview_fates_key(p26)
        self.assertEqual(int(fk26[0, 0]), 1)
        self.assertEqual(int(fk26[0, 1]), 2)
        self.assertEqual(int(fk26[1, 23]), 4)

        # Arb24 47-plane tensor: planes 13..16 are OPPONENT STATS (must be IGNORED!), fates live at 28..31!
        p47 = torch.zeros(2, L.T2_ARB_PLANES, SL.N, SL.N)
        p47[:, 13:16] = 1.0  # poison legacy fate slice with opp unit stats!
        p47[0, 28, 0, 0] = 1.0  # stay -> 1
        p47[0, 29, 0, 1] = 1.0  # kill -> 2
        p47[1, 30, 2, 3] = 1.0  # unsummon -> 4
        fk47 = L._lview_fates_key(p47)
        self.assertEqual(int(fk47[0, 0]), 1)
        self.assertEqual(int(fk47[0, 1]), 2)
        self.assertEqual(int(fk47[0, 50]), 0)  # must NOT read plane 13..16!
        self.assertEqual(int(fk47[1, 23]), 4)

        # Bit-exact match between _lview_fates_key(expand_planes(...)) and _lview_fates_key_from_nflags(nflags)
        t2 = L.T2NetArb(16, 16, 1, lview=True)
        nflags = torch.arange(64, dtype=torch.int32).repeat(2)[: SL.CELLS].view(1, SL.CELLS)
        rboard = torch.zeros(1, SL.CELLS, dtype=torch.int32)
        rterr = torch.zeros(1, SL.CELLS, dtype=torch.int32)
        nfinal = torch.zeros(1, SL.CELLS, dtype=torch.int32)
        rtbl = torch.zeros(1, L.MAX_ROSTER_SLOTS, L.D_UNIT)
        planes47 = t2.expand_planes(rboard, rterr, rtbl, nfinal, nflags)
        torch.testing.assert_close(L._lview_fates_key(planes47), L._lview_fates_key_from_nflags(nflags))

    def test_hscache_u4096_vs_b16_onnx_parity_and_static_trt10_ops(self):
        torch.manual_seed(99)
        t0 = L.RosterT0Net().eval()
        n1 = L.PosNetArb(32, 2).eval()
        tr = L.TrunkArb(n1).eval()
        t2 = L.T2NetArb(32, 24, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True).eval()

        with tempfile.TemporaryDirectory() as td:
            L.export_onnx_arb(t0, tr, t2, td, dev="cpu", t1_node=True, t1_trunk=False)
            for fn in ("t0.onnx", "tier1.onnx", "tier2.onnx"):
                m = onnx.load(os.path.join(td, fn))
                ops = {n.op_type for n in m.graph.node}
                for forbidden in ("GatherElements", "ScatterElements", "Range", "OneHot"):
                    self.assertNotIn(forbidden, ops, f"{fn} contains forbidden TRT10 op {forbidden}")

            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            sess_t0 = ort.InferenceSession(os.path.join(td, "t0.onnx"), so, providers=["CPUExecutionProvider"])
            sess_t1 = ort.InferenceSession(os.path.join(td, "tier1.onnx"), so, providers=["CPUExecutionProvider"])
            sess = ort.InferenceSession(os.path.join(td, "tier2.onnx"), so, providers=["CPUExecutionProvider"])

            # Verify exact shared ONNX contract names & order
            self.assertEqual(
                [o.name for o in sess_t0.get_outputs()],
                ["t0_ctx", "t0_slot", "r_final48", "r_reinf48", "r_tbl16", "r_slot_fc", "r_stat_b"],
            )
            self.assertEqual([o.name for o in sess_t1.get_outputs()], ["v1", "h"])
            self.assertEqual(
                [i.name for i in sess.get_inputs()],
                [
                    "yh_base", "ufinal48", "ureinf48", "utbl16", "uslot_fc", "ustat_b",
                    "hidx", "nfinal", "nflags", "nreinf", "nscal",
                    "k_slot", "k_src", "k_dst", "k_mv_scale", "k_sp_idx", "k_sp_mask",
                ],
            )
            self.assertEqual([o.name for o in sess.get_outputs()], ["logit", "value", "v2", "energy"])

            rng = np.random.default_rng(77)
            B = 16
            U_big = 4096
            ch = 24
            slots_pick = rng.choice(U_big, size=B, replace=False).astype(np.int32)

            # Build U=4096 ring buffer of folded fp16 tensors
            yh_big = rng.standard_normal((U_big, ch, SL.N, SL.N)).astype(np.float16)
            uf48_big = rng.standard_normal((U_big, 27, ch)).astype(np.float16)
            ur48_big = rng.standard_normal((U_big, 48, ch)).astype(np.float16)
            utbl16_big = rng.uniform(0.0, 1.0, size=(U_big, L.MAX_ROSTER_SLOTS, L.D_UNIT_PAD)).astype(np.float16)
            utbl16_big[:, :, L.D_UNIT:] = 0.0
            usfc_big = rng.standard_normal((U_big, L.MAX_ROSTER_SLOTS, 32)).astype(np.float16)
            ustb_big = rng.standard_normal((U_big, L.MAX_ROSTER_SLOTS, 2)).astype(np.float16)

            nfinal = rng.integers(0, 27, size=(B, SL.CELLS), dtype=np.int32)
            nflags = rng.integers(0, 64, size=(B, SL.CELLS), dtype=np.int32)
            nreinf = rng.integers(0, 3, size=(B, L.MAX_ROSTER_SLOTS, 2)).astype(np.float32)
            nscal = rng.uniform(0.0, 1.0, size=(B, L.N_GLOBAL_SCALARS)).astype(np.float32)
            kid = rng.integers(0, B * SL.CELLS * L.LV_SLOTS_ARB, size=(B * 32,), dtype=np.int32)
            k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask = L.pack_arb_sparse_kids(kid)

            out_big = sess.run(
                None,
                {
                    "yh_base": yh_big,
                    "ufinal48": uf48_big,
                    "ureinf48": ur48_big,
                    "utbl16": utbl16_big,
                    "uslot_fc": usfc_big,
                    "ustat_b": ustb_big,
                    "hidx": slots_pick,
                    "nfinal": nfinal,
                    "nflags": nflags,
                    "nreinf": nreinf,
                    "nscal": nscal,
                    "k_slot": k_slot,
                    "k_src": k_src,
                    "k_dst": k_dst,
                    "k_mv_scale": k_mv_scale,
                    "k_sp_idx": k_sp_idx,
                    "k_sp_mask": k_sp_mask,
                },
            )
            out_packed = sess.run(
                None,
                {
                    "yh_base": yh_big[slots_pick],
                    "ufinal48": uf48_big[slots_pick],
                    "ureinf48": ur48_big[slots_pick],
                    "utbl16": utbl16_big[slots_pick],
                    "uslot_fc": usfc_big[slots_pick],
                    "ustat_b": ustb_big[slots_pick],
                    "hidx": np.arange(B, dtype=np.int32),
                    "nfinal": nfinal,
                    "nflags": nflags,
                    "nreinf": nreinf,
                    "nscal": nscal,
                    "k_slot": k_slot,
                    "k_src": k_src,
                    "k_dst": k_dst,
                    "k_mv_scale": k_mv_scale,
                    "k_sp_idx": k_sp_idx,
                    "k_sp_mask": k_sp_mask,
                },
            )
            for name, a, b in zip(("logit", "value", "v2", "energy"), out_big, out_packed):
                diff = float(np.max(np.abs(a - b)))
                self.assertLess(diff, 1e-6, f"HsCache U=4096 vs U=16 mismatch on {name}: {diff:.3e}")

            # Also verify forward_energy matches T2NetArb.forward energy scalar (< 1e-5)
            with torch.no_grad():
                h_t = torch.from_numpy(rng.standard_normal((B, 32, SL.N, SL.N)).astype(np.float32))
                rb_t = torch.from_numpy(rng.integers(0, 53, size=(B, SL.CELLS), dtype=np.int32))
                rt_t = torch.from_numpy(rng.integers(0, 4, size=(B, SL.CELLS), dtype=np.int32))
                tbl_t = torch.from_numpy(rng.uniform(0.0, 1.0, size=(B, L.MAX_ROSTER_SLOTS, L.D_UNIT)).astype(np.float32))
                ctx_t = torch.from_numpy(rng.standard_normal((B, L.T0_CTX_DIM)).astype(np.float32))
                slot_t = torch.from_numpy(rng.standard_normal((B, L.MAX_ROSTER_SLOTS, L.T0_SLOT_DIM)).astype(np.float32))
                nf_t = torch.from_numpy(nfinal)
                nfl_t = torch.from_numpy(nflags)
                nr_t = torch.from_numpy(nreinf)
                ns_t = torch.from_numpy(nscal)
                _, _, _, ex = t2(h_t, rb_t, rt_t, tbl_t, ctx_t, slot_t, nf_t, nfl_t, nr_t, ns_t)
                planes47 = t2.expand_planes(rb_t, rt_t, tbl_t, nf_t, nfl_t)
                fe = t2.forward_energy(h_t, torch.arange(B), planes47, ns_t, nr_t, tbl_t, ctx_t)
                self.assertLess(float((ex[:, 1] - fe).abs().max()), 1e-5)

    def test_folded_ultrasparse_all_variants_and_slot_families(self):
        """Verify V3b Folded + UltraSparse exact parity across:
        - standard BN + MoveGather + T2 root v1
        - Affine2d + move_gather=None + vhead_res=True + kid_adv=True + t1_trunk=True
        covering Fates (0..2), Moves (3..39, in-bounds & OOB), Spawn-skip/Zombie (40..41),
        Spawns (42..65), Exile (66), and padded dummy kids."""
        orig_norm, orig_gp, orig_se = SL.NORM, SL.GPOOL, SL.GPOOL_SE
        try:
            configs = [
                dict(norm="bn", gpool=True, gpool_se=True, kid_move_gather=True, vhead_res=False, kid_adv=False, t1_node=True, t1_trunk=False),
                dict(norm="affine", gpool=True, gpool_se=False, kid_move_gather=False, vhead_res=True, kid_adv=True, t1_node=False, t1_trunk=True),
            ]
            for ci, cfg in enumerate(configs):
                torch.manual_seed(300 + ci)
                SL.NORM = cfg["norm"]
                SL.GPOOL = cfg["gpool"]
                SL.GPOOL_SE = cfg["gpool_se"]
                t0 = L.RosterT0Net()
                n1 = L.PosNetArb(32, 2)
                tr = L.TrunkArb(n1)
                t2 = L.T2NetArb(
                    32, 24, 2, lview=True, energy_arch="conv3x3_pool",
                    vhead_res=cfg["vhead_res"], kid_move_gather=cfg["kid_move_gather"], kid_adv=cfg["kid_adv"],
                )
                # Populate non-zero weights into zero-init receivers so every folded branch is exercised!
                with torch.no_grad():
                    n1.t0_film.weight.normal_(0.0, 0.05)
                    n1.t0_film.bias.normal_(0.0, 0.05)
                    t2.ctx_to_inp.weight.normal_(0.0, 0.05)
                    t2.spawn_gather.stat_q.weight.normal_(0.0, 0.05)
                    t2.spawn_gather.stat_b.weight.normal_(0.0, 0.05)
                    t2.spawn_gather.q_proj.weight.normal_(0.0, 0.05)
                    t2.spawn_gather.b_proj.weight.normal_(0.0, 0.05)
                    t2.kid.weight.normal_(0.0, 0.05)
                    t2.kid.bias.normal_(0.0, 0.05)
                    if t2.move_gather is not None:
                        t2.move_gather.q.weight.normal_(0.0, 0.05)
                    if t2.vhead_res is not None:
                        for p in t2.vhead_res.parameters():
                            p.normal_(0.0, 0.05)
                    if isinstance(t2.inp[1], torch.nn.BatchNorm2d):
                        t2.inp[1].running_mean.normal_(0.0, 0.3)
                        t2.inp[1].running_var.uniform_(0.5, 2.0)
                        t2.inp[1].weight.uniform_(0.5, 1.5)
                        t2.inp[1].bias.normal_(0.0, 0.2)
                t0.eval()
                tr.eval()
                t2.eval()

                with tempfile.TemporaryDirectory() as td:
                    L.export_onnx_arb(
                        t0, tr, t2, td, dev="cpu",
                        t1_node=cfg["t1_node"], t1_trunk=cfg["t1_trunk"], folded=True,
                    )
                    # Confirm all 17 inputs remain in tier2.onnx even when move_gather is None!
                    so = ort.SessionOptions()
                    so.intra_op_num_threads = 2
                    so.inter_op_num_threads = 1
                    s2 = ort.InferenceSession(os.path.join(td, "tier2.onnx"), so, providers=["CPUExecutionProvider"])
                    self.assertEqual(len(s2.get_inputs()), 17)
                    res = R.verify_folded_parity(
                        t0, tr, t2, td,
                        t1_node=cfg["t1_node"], t1_trunk=cfg["t1_trunk"],
                        batch=6, seed=1000 + ci, pt_tol=1e-5, ort_tol=3e-3, ort_prob_tol=1e-3,
                    )
                    for k, v in res["pt"].items():
                        self.assertLess(v, 1e-5, f"cfg[{ci}].pt.{k}={v}")
                    for k in ("logit", "energy"):
                        self.assertLess(res["ort_vs_orig"][k], 3e-3, f"cfg[{ci}].ort.{k}={res['ort_vs_orig'][k]}")
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = orig_norm, orig_gp, orig_se

    def test_reexport_arb24_fast_on_gen557_and_pt_preservation(self):
        """Verify `reexport_arb24_fast.py` preserves `.pt` & `opt.pt` untouched and achieves exact
        PyTorch FP32 & ORT CPU FP16-cache parity on real `gen557` weights."""
        import hashlib

        # 1. In-place re-export preservation test on a small synthetic checkpoint (incl. opt.pt)
        orig_norm, orig_gp, orig_se = SL.NORM, SL.GPOOL, SL.GPOOL_SE
        try:
            torch.manual_seed(55)
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            t0 = L.RosterT0Net().eval()
            n1 = L.PosNetArb(32, 2).eval()
            tr = L.TrunkArb(n1).eval()
            t2 = L.T2NetArb(32, 24, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True).eval()
            with tempfile.TemporaryDirectory() as td:
                torch.save(t0.state_dict(), os.path.join(td, "t0.pt"))
                torch.save(n1.state_dict(), os.path.join(td, "net.pt"))
                torch.save(t2.state_dict(), os.path.join(td, "t2.pt"))
                opt_path = os.path.join(td, "opt.pt")
                with open(opt_path, "wb") as f:
                    f.write(b"dummy-opt-sentinel-bytes")
                with open(os.path.join(td, "meta.json"), "w") as f:
                    json.dump({
                        "arb_roster": True, "t1_arch": "pos:32x2", "arch": "24x2",
                        "norm": "bn", "gpool": True, "gpool_se": True,
                        "energy_arch": "conv3x3_pool", "kid_move_gather": True, "t1_node": True,
                    }, f)
                # Export legacy unfolded first
                L.export_onnx_arb(t0, tr, t2, td, dev="cpu", t1_node=True, t1_trunk=False, folded=False)
                before_hashes = {
                    fn: hashlib.sha256(open(os.path.join(td, fn), "rb").read()).hexdigest()
                    for fn in ("t0.pt", "net.pt", "t2.pt", "opt.pt", "meta.json")
                }
                R.reexport_dir(td, verify=True)
                for fn, h0 in before_hashes.items():
                    h1 = hashlib.sha256(open(os.path.join(td, fn), "rb").read()).hexdigest()
                    self.assertEqual(h0, h1, f"reexport_dir mutated {fn}!")
                with open(os.path.join(td, "lattice.json")) as f:
                    lat = json.load(f)
                self.assertTrue(lat["arb_folded"])
                self.assertEqual(lat["c_hs"], 24)
                self.assertEqual(lat["d_unit_pad"], 16)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = orig_norm, orig_gp, orig_se

        # 2. Real `gen557` weights parity check (to tempdir, never mutating gen557!)
        src557 = _find_gen557_dir()
        if src557 is None:
            self.skipTest("gen557 checkpoint not found on disk")
        with tempfile.TemporaryDirectory() as td:
            res = R.reexport_dir(src557, dst_dir=td, verify=True)
            self.assertIsNotNone(res)
            for k in ("t0_ctx", "t0_slot", "v1", "logit", "value", "v2"):
                self.assertLess(res["pt"][k], 1e-5, f"gen557.pt.{k}={res['pt'][k]}")
            self.assertLess(res["pt"]["energy"], 2e-5, f"gen557.pt.energy={res['pt']['energy']}")
            for k in ("logit", "energy"):
                self.assertLess(res["ort_vs_orig"][k], 3e-3, f"gen557.ort.{k}={res['ort_vs_orig'][k]}")
            for k in ("value", "v2"):
                self.assertLess(res["ort_vs_orig"][k], 1e-3, f"gen557.ort.{k}={res['ort_vs_orig'][k]}")

    def test_upgrade_to_arb24_against_real_gen532(self):
        src = _find_gen532_dir()
        if src is None:
            self.skipTest("gen532 checkpoint not found on disk")
        with tempfile.TemporaryDirectory() as td:
            res = U.upgrade_dir(src, td, seed=0, verify=True, tol=1e-5)
            self.assertIsNotNone(res)
            self.assertEqual(set(res.keys()), {"a_canonical_empty", "b_canonical_rw_reinf", "c_shuffled_rw_reinf"})
            for sc_name, sc in res.items():
                self.assertTrue(sc["arb_folded"])
                for k in ("v1_prob", "kid_value", "v2_prob", "folded_v1_prob", "folded_kid_value", "folded_v2_prob"):
                    self.assertLess(sc["pt"][k], 1e-5, f"{sc_name}.pt.{k}={sc['pt'][k]}")
                for k in ("h", "kid_logit", "energy", "forward_energy", "folded_kid_logit", "folded_energy"):
                    self.assertLess(sc["pt_rel"][k], 2e-6, f"{sc_name}.pt_rel.{k}={sc['pt_rel'][k]}")
                    self.assertLess(sc["pt"][k], 2e-5, f"{sc_name}.pt.{k}={sc['pt'][k]}")
                for k in ("t0_ctx_vs_pt", "t0_slot_vs_pt", "v1_prob"):
                    self.assertLess(sc["ort"][k], 1e-5, f"{sc_name}.ort.{k}={sc['ort'][k]}")
                for k in ("kid_value", "v2_prob"):
                    self.assertLess(sc["ort"][k], 1e-3, f"{sc_name}.ort.{k}={sc['ort'][k]}")
                for k in ("kid_logit", "energy"):
                    self.assertLess(sc["ort"][k], 3e-3, f"{sc_name}.ort.{k}={sc['ort'][k]}")

    def test_lever_c_fused_resblock_export_parity_and_non_mutation(self):
        """Verify Lever C `FusedResBlockExport` / `fuse_resblocks_for_export`:
        - Exact FP32 parity (< 1e-5) across BatchNorm2d and Affine2d, and all (gp, se) combinations
          (gp+se, gp-only, se-only, neither).
        - NEVER mutates live training ResBlocks or `.pt` state_dict keys.
        - Emits 4D AveragePool + MaxPool + fused 1x1 Conv2d with ZERO forbidden TRT-10 ops and ZERO ReduceMax.
        - Applied inside BOTH Tier1ExportArbFolded (PosNetArb + T2 root) and Tier2ExportArbFolded."""
        orig_norm, orig_gp, orig_se = SL.NORM, SL.GPOOL, SL.GPOOL_SE
        try:
            for norm in ("bn", "affine"):
                SL.NORM = norm
                for gp, se in ((True, True), (True, False), (False, True), (False, False)):
                    SL.GPOOL, SL.GPOOL_SE = gp, se
                    torch.manual_seed(1200 + (10 if norm == "affine" else 0) + (2 if gp else 0) + (1 if se else 0))
                    ch = 16
                    blk = SL.ResBlock(ch, gpool=gp, gpool_se=se)
                    with torch.no_grad():
                        if blk.gp is not None:
                            blk.gp.weight.normal_(0.0, 0.2)
                            blk.gp.bias.normal_(0.0, 0.2)
                        if blk.se is not None:
                            blk.se.weight.normal_(0.0, 0.2)
                            blk.se.bias.normal_(0.0, 0.2)
                        if norm == "bn":
                            for bn in (blk.b1, blk.b2):
                                bn.running_mean.normal_(0.0, 0.3)
                                bn.running_var.uniform_(0.5, 2.0)
                                bn.weight.uniform_(0.6, 1.4)
                                bn.bias.normal_(0.0, 0.2)
                        else:
                            for af in (blk.n1, blk.n2):
                                af.gamma.uniform_(0.6, 1.4)
                                af.beta.normal_(0.0, 0.2)
                                af.scale.fill_(0.7)
                    blk.eval()
                    orig_keys = list(blk.state_dict().keys())
                    orig_sd = {k: v.clone() for k, v in blk.state_dict().items()}

                    seq = torch.nn.Sequential(blk).eval()
                    fused_seq = L.fuse_resblocks_for_export(seq).eval()

                    # Original module MUST be 100% untouched
                    self.assertIsInstance(seq[0], SL.ResBlock)
                    self.assertEqual(list(blk.state_dict().keys()), orig_keys)
                    for k, v in blk.state_dict().items():
                        torch.testing.assert_close(v, orig_sd[k], rtol=0.0, atol=0.0)

                    if gp or se:
                        self.assertIsInstance(fused_seq[0], L.FusedResBlockExport)
                        exp_out = 2 * ch if (gp and se) else ch
                        self.assertEqual(tuple(fused_seq[0].gp_se_conv.weight.shape), (exp_out, 2 * ch, 1, 1))
                    else:
                        self.assertIsInstance(fused_seq[0], SL.ResBlock)
                        self.assertIsNot(fused_seq[0], seq[0])

                    x = torch.randn(4, ch, SL.N, SL.N)
                    with torch.no_grad():
                        y_ref = seq(x)
                        y_new = fused_seq(x)
                    max_diff = float((y_ref - y_new).abs().max())
                    self.assertLess(max_diff, 1e-5, f"Lever C parity failed for norm={norm} gp={gp} se={se}: {max_diff}")

                    if gp or se:
                        with tempfile.TemporaryDirectory() as td:
                            p = os.path.join(td, "blk.onnx")
                            torch.onnx.export(
                                fused_seq, (x,), p,
                                input_names=["x"], output_names=["y"],
                                dynamic_axes={"x": {0: "b"}, "y": {0: "b"}},
                                opset_version=17, dynamo=False,
                            )
                            om = onnx.load(p)
                            onnx.checker.check_model(om)
                            ops = {n.op_type for n in om.graph.node}
                            for fop in R.FORBIDDEN_TRT10_OPS:
                                self.assertNotIn(fop, ops)
                            self.assertIn("AveragePool", ops)
                            self.assertIn("MaxPool", ops)
                            self.assertNotIn("ReduceMax", ops)
                            self.assertNotIn("ReduceMean", ops)

            # Verify full Tier1ExportArbFolded + Tier2ExportArbFolded fuse BOTH PosNetArb & T2 blocks
            # without mutating live trunk / t2 weights or state_dict keys!
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            torch.manual_seed(1337)
            t0 = L.RosterT0Net().eval()
            n1 = L.PosNetArb(32, 2).eval()
            tr = L.TrunkArb(n1).eval()
            t2 = L.T2NetArb(32, 24, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True).eval()
            with torch.no_grad():
                for mod in (n1, t2):
                    for m in mod.modules():
                        if isinstance(m, SL.ResBlock):
                            m.gp.weight.normal_(0.0, 0.1)
                            m.gp.bias.normal_(0.0, 0.1)
                            m.se.weight.normal_(0.0, 0.1)
                            m.se.bias.normal_(0.0, 0.1)
            n1_keys_before = list(n1.state_dict().keys())
            t2_keys_before = list(t2.state_dict().keys())

            f_w = L.fold_t2_arb_weights(t2)
            m1_fused = L.Tier1ExportArbFolded(tr, t2, use_t2_value=True, pos_value=False, folded=f_w, fp16_out=False).eval()
            m2_fused = L.Tier2ExportArbFolded(t2, folded=f_w).eval()

            # Both PosNetArb blocks AND T2 root blocks in T1, and T2 blocks in T2, are FusedResBlockExport
            self.assertTrue(all(isinstance(b, L.FusedResBlockExport) for b in m1_fused.trunk.net.blocks))
            self.assertTrue(all(isinstance(b, L.FusedResBlockExport) for b in m1_fused.blocks))
            self.assertTrue(all(isinstance(b, L.FusedResBlockExport) for b in m2_fused.blocks))
            # Live training modules are untouched!
            self.assertTrue(all(isinstance(b, SL.ResBlock) for b in tr.net.blocks))
            self.assertTrue(all(isinstance(b, SL.ResBlock) for b in t2.blocks))
            self.assertEqual(list(n1.state_dict().keys()), n1_keys_before)
            self.assertEqual(list(t2.state_dict().keys()), t2_keys_before)

            with tempfile.TemporaryDirectory() as td:
                L.export_onnx_arb(t0, tr, t2, td, dev="cpu", t1_node=True, t1_trunk=False, folded=True)
                for fn, exp_blocks in (("tier1.onnx", 4), ("tier2.onnx", 2)):
                    om = onnx.load(os.path.join(td, fn))
                    ops = {n.op_type for n in om.graph.node}
                    self.assertIn("AveragePool", ops, f"{fn} missing AveragePool (Lever C)")
                    self.assertIn("MaxPool", ops, f"{fn} missing MaxPool (Lever C)")
                    blk_avg = [n for n in om.graph.node if n.op_type == "AveragePool" and "/blocks/" in n.name]
                    blk_max = [n for n in om.graph.node if n.op_type == "MaxPool" and "/blocks/" in n.name]
                    self.assertEqual(len(blk_avg), exp_blocks, f"{fn} expected {exp_blocks} block AveragePool nodes")
                    self.assertEqual(len(blk_max), exp_blocks, f"{fn} expected {exp_blocks} block MaxPool nodes")
                    blk_red = [
                        n.name for n in om.graph.node
                        if n.op_type in ("ReduceMax", "ReduceMean") and "/blocks/" in n.name
                    ]
                    self.assertEqual(blk_red, [], f"{fn} still has Reduce ops inside ResBlocks: {blk_red}")
                    if fn == "tier1.onnx":
                        self.assertNotIn("ReduceMax", ops, "tier1.onnx should contain zero ReduceMax")
                    for fop in R.FORBIDDEN_TRT10_OPS:
                        self.assertNotIn(fop, ops)
                res = R.verify_folded_parity(t0, tr, t2, td, t1_node=True, t1_trunk=False, batch=6, seed=1337)
                for k, v in res["pt"].items():
                    self.assertLess(v, 1e-5, f"Lever C full parity failed on {k}: {v:.3e}")
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = orig_norm, orig_gp, orig_se

    def test_lever_a_t1_int8_qdq_export_and_cli(self):
        """Verify Lever A (`--t1-int8`):
        - Produces valid opset-17 `QuantizeLinear`/`DequantizeLinear` (INT8) on ONLY `PosNetArb`
          `128->128` 3x3 convs (excluding stem, gpool-se 1x1, yh_base 1x1, T2 root 48->48, vhead, and all of tier2.onnx).
        - Loads cleanly in ORT CPU and matches FP32 closely.
        - Writes `"t1_int8": true` to `lattice.json` when enabled (and omits it when disabled).
        - Works via both `reexport_arb24_fast.py --t1-int8 --cal-data` and `minions_lattice_learner.py --t1-int8`."""
        orig_norm, orig_gp, orig_se = SL.NORM, SL.GPOOL, SL.GPOOL_SE
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            torch.manual_seed(2026)
            t0 = L.RosterT0Net().eval()
            n1 = L.PosNetArb(128, 2).eval()
            tr = L.TrunkArb(n1).eval()
            t2 = L.T2NetArb(128, 48, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True).eval()

            with tempfile.TemporaryDirectory() as td:
                data_dir = os.path.join(td, "data")
                _make_synthetic_arb_dir(data_dir, seed=77, n_rosters=4, n_t1=32, n_t2=16, n_e_groups=4)

                # 1. Default FP16 export omits "t1_int8" and has ZERO Q/DQ nodes
                out_fp16 = os.path.join(td, "out_fp16")
                os.makedirs(out_fp16)
                L.export_onnx_arb(t0, tr, t2, out_fp16, dev="cpu", t1_node=True, t1_trunk=False, folded=True)
                with open(os.path.join(out_fp16, "lattice.json")) as f:
                    lat_fp16 = json.load(f)
                self.assertNotIn("t1_int8", lat_fp16)
                m1_fp16 = onnx.load(os.path.join(out_fp16, "tier1.onnx"))
                ops_fp16 = {n.op_type for n in m1_fp16.graph.node}
                self.assertNotIn("QuantizeLinear", ops_fp16)
                self.assertNotIn("DequantizeLinear", ops_fp16)

                # 2. Direct Lever A export with calibration data
                out_i8 = os.path.join(td, "out_i8")
                os.makedirs(out_i8)
                cal_in, eval_in, is_disj = L.load_t1_cal_inputs(t0, data_dir, n_samples=24, n_eval=8, seed=123, dev="cpu")
                self.assertTrue(is_disj)
                self.assertEqual(len(cal_in["rboard"]), 24)
                self.assertEqual(len(eval_in["rboard"]), 8)

                L.export_onnx_arb(
                    t0, tr, t2, out_i8, dev="cpu",
                    t1_node=True, t1_trunk=False, folded=True,
                    t1_int8=True, t1_cal_inputs=cal_in,
                )
                with open(os.path.join(out_i8, "lattice.json")) as f:
                    lat_i8 = json.load(f)
                self.assertTrue(lat_i8.get("t1_int8"))
                self.assertTrue(lat_i8.get("arb_folded"))

                # Validate ONNX opset 17, checker, ZERO forbidden ops, and exact 4 quantized 128->128 convs
                m1 = onnx.load(os.path.join(out_i8, "tier1.onnx"))
                onnx.checker.check_model(m1)
                opset = max((op.version for op in m1.opset_import if op.domain in ("", "ai.onnx")), default=0)
                self.assertEqual(opset, 17)
                inits = {t.name: t for t in m1.graph.initializer}
                q_nodes = [n for n in m1.graph.node if n.op_type == "QuantizeLinear"]
                dq_nodes = [n for n in m1.graph.node if n.op_type == "DequantizeLinear"]
                dq_by_out = {n.output[0]: n for n in dq_nodes}
                q_by_out = {n.output[0]: n for n in q_nodes}
                q_convs = []
                non_q_3x3_shapes = []
                for n in m1.graph.node:
                    if n.op_type != "Conv":
                        continue
                    if n.input[1] in dq_by_out:
                        self.assertIn(n.input[0], dq_by_out)
                        wq = q_by_out[dq_by_out[n.input[1]].input[0]]
                        w_dims = list(inits[wq.input[0]].dims)
                        self.assertEqual(w_dims, [128, 128, 3, 3], f"non-128->128 conv quantized: {n.name} {w_dims}")
                        q_convs.append(n.name)
                    else:
                        self.assertNotIn(n.input[0], dq_by_out)
                        w_t = inits.get(n.input[1])
                        if w_t is not None and list(w_t.dims)[2:] == [3, 3]:
                            non_q_3x3_shapes.append(list(w_t.dims))
                # Exactly 4 quantized convs (2 PosNetArb ResBlocks x 2 convs), while stem (128,118,3,3)
                # and all 4 T2 root 48->48 convs remain unquantized!
                self.assertEqual(len(q_convs), 4)
                self.assertEqual(len(q_nodes), 8)
                self.assertEqual(len(dq_nodes), 8)
                self.assertIn([48, 48, 3, 3], non_q_3x3_shapes)
                self.assertEqual(non_q_3x3_shapes.count([48, 48, 3, 3]), 4)
                self.assertTrue(any(s[0] == 128 and s[1] != 128 for s in non_q_3x3_shapes), "stem conv missing")
                # All zero-points are INT8
                for qn in q_nodes:
                    self.assertEqual(inits[qn.input[2]].data_type, onnx.TensorProto.INT8)
                # tier2.onnx and t0.onnx MUST have ZERO Q/DQ nodes
                for fn in ("t0.onnx", "tier2.onnx"):
                    ops_other = {n.op_type for n in onnx.load(os.path.join(out_i8, fn)).graph.node}
                    self.assertNotIn("QuantizeLinear", ops_other)
                    self.assertNotIn("DequantizeLinear", ops_other)

                # Verify ORT CPU loads & runs cleanly with good accuracy vs FP32
                vres = R.verify_t1_int8_export(
                    t0, tr, t2, out_i8, eval_in, eval_is_disjoint=True, t1_node=True, t1_trunk=False
                )
                self.assertEqual(vres["t1_int8_acc"]["n_qdq_convs"], 4)
                self.assertLess(vres["t1_int8_acc"]["v1_mae"], 0.05)

                # 3. Verify reexport_arb24_fast.py --t1-int8 --cal-data end-to-end
                ckpt_dir = os.path.join(td, "ckpt")
                os.makedirs(ckpt_dir)
                torch.save(t0.state_dict(), os.path.join(ckpt_dir, "t0.pt"))
                torch.save(n1.state_dict(), os.path.join(ckpt_dir, "net.pt"))
                torch.save(t2.state_dict(), os.path.join(ckpt_dir, "t2.pt"))
                with open(os.path.join(ckpt_dir, "meta.json"), "w") as f:
                    json.dump({
                        "arb_roster": True, "t1_arch": "pos:128x2", "arch": "48x2",
                        "norm": "bn", "gpool": True, "gpool_se": True,
                        "energy_arch": "conv3x3_pool", "kid_move_gather": True, "t1_node": True,
                    }, f)
                reexp_out = os.path.join(td, "reexp_i8")
                rres = R.reexport_dir(ckpt_dir, dst_dir=reexp_out, verify=True, t1_int8=True, cal_data=data_dir, cal_samples=24)
                self.assertEqual(rres["t1_int8_acc"]["n_qdq_convs"], 4)
                with open(os.path.join(reexp_out, "lattice.json")) as f:
                    self.assertTrue(json.load(f).get("t1_int8"))

                # 4. Verify minions_lattice_learner.py --t1-int8 --export-only CLI end-to-end
                cli_out = os.path.join(td, "cli_i8")
                os.makedirs(cli_out)
                script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minions_lattice_learner.py")
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["MINIONS_N"] = "10"
                proc = subprocess.run(
                    [
                        sys.executable, script,
                        "--arb-roster", "--export-only", "--t1-int8",
                        "--t0", os.path.join(ckpt_dir, "t0.pt"),
                        "--t1", os.path.join(ckpt_dir, "net.pt"),
                        "--init", os.path.join(ckpt_dir, "t2.pt"),
                        "--data", data_dir,
                        "--t1-arch", "pos:128x2", "--arch", "48x2",
                        "--lview", "--t1-node", "--gpool", "--gpool-se", "--kid-move-gather",
                        "--energy-arch", "conv3x3_pool",
                        "--out", cli_out,
                    ],
                    env=env, capture_output=True, text=True,
                )
                self.assertEqual(proc.returncode, 0, f"CLI --t1-int8 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
                with open(os.path.join(cli_out, "lattice.json")) as f:
                    self.assertTrue(json.load(f).get("t1_int8"))
                with open(os.path.join(cli_out, "meta.json")) as f:
                    self.assertTrue(json.load(f).get("t1_int8"))
                m1_cli = onnx.load(os.path.join(cli_out, "tier1.onnx"))
                self.assertEqual(sum(1 for n in m1_cli.graph.node if n.op_type == "QuantizeLinear"), 8)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = orig_norm, orig_gp, orig_se


if __name__ == "__main__":
    unittest.main(verbosity=2)
