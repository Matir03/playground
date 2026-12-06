"""CPU-only unit tests for Multi-Point Play Wave 2 (16/22 scalars, mixed chunks, and add_mp_scalars surgery)."""

import json
import os
import struct
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_steps_learner as SL  # noqa: E402
import minions_lattice_learner as L  # noqa: E402
import add_mp_scalars as AMP  # noqa: E402
import warmup_mp_equity as WMP  # noqa: E402


def _write_chunk(path, magic, version, recs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = magic + struct.pack("<III", version, len(recs), recs.dtype.itemsize)
    with open(path, "wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(recs).tobytes())


def _pack_active(indices):
    arr = np.zeros(SL.MAX_ACTIVE, dtype="<u2")
    arr[: len(indices)] = indices
    return arr, len(indices)


class TestMpScalars(unittest.TestCase):
    def setUp(self):
        self.dev = torch.device("cpu")

    def test_constants_and_record_sizes(self):
        self.assertEqual(SL.N_SCALARS_S16, 16)
        self.assertEqual(SL.N_SCALARS, 22)
        self.assertEqual(SL.N_MP_SCALARS, 6)
        self.assertEqual(L.POS_SCALARS_S16, 13)
        self.assertEqual(L.POS_SCALARS_S22, 19)
        self.assertEqual(SL.REC_BYTES_S16, 16 + 2 * SL.MAX_ACTIVE + 4 * 16)
        self.assertEqual(SL.REC_BYTES, 16 + 2 * SL.MAX_ACTIVE + 4 * 22)
        self.assertEqual(L.T2_REC_BYTES_S16, 16 + 4 * SL.MAX_ACTIVE + 8 * 16)
        self.assertEqual(L.T2_REC_BYTES, 16 + 4 * SL.MAX_ACTIVE + 8 * 22)
        self.assertEqual(L.E_REC_BYTES_S16, 20 + 2 * SL.MAX_ACTIVE + 4 * 16)
        self.assertEqual(L.E_REC_BYTES, 20 + 2 * SL.MAX_ACTIVE + 4 * 22)
        self.assertEqual(L.OLD_REC_BYTES_S16, 4 + 4 * SL.MAX_ACTIVE + 8 * 16)
        self.assertEqual(L.OLD_REC_BYTES, 4 + 4 * SL.MAX_ACTIVE + 8 * 22)

    def test_upcast_mp_scalars_exact_1pt_ground_truth(self):
        rng = np.random.default_rng(7)
        sc16 = rng.uniform(0.0, 0.9, size=(4, 16)).astype(np.float32)
        sc16[0, 12] = 1.0
        sc16[1, 12] = 29.0 / 30.0
        sc16[2, 12] = 1.0 - 5e-7
        sc16[3, 12] = 0.0

        # exact_turn=True (MLT2 only, where `turn` is real `base.turn`)
        turns = np.array([0, 1, 5, 0], dtype=np.uint16)
        up_t = SL.upcast_mp_scalars(sc16, turn=turns, exact_turn=True)
        self.assertEqual(up_t.shape, (4, 22))
        np.testing.assert_array_equal(up_t[:, :16], sc16)
        np.testing.assert_array_equal(up_t[:, 16], np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32))
        np.testing.assert_allclose(up_t[:, 17:19], np.float32(1.0 / 3.0), rtol=0, atol=0)
        np.testing.assert_array_equal(up_t[:, 19:22], np.zeros((4, 3), dtype=np.float32))

        # exact_turn=False (default; MSTP virtual_turn, MLTE, MLTO): sc[:, 16] == 0.0 even when turn == 0 or sc[:, 12] == 1.0
        for kw in ({"turn": turns, "exact_turn": False}, {"turn": None, "exact_turn": False}, {}):
            up_f = SL.upcast_mp_scalars(sc16, **kw)
            np.testing.assert_array_equal(up_f[:, :16], sc16)
            np.testing.assert_array_equal(up_f[:, 16], np.zeros(4, dtype=np.float32))
            np.testing.assert_allclose(up_f[:, 17:19], np.float32(1.0 / 3.0), rtol=0, atol=0)
            np.testing.assert_array_equal(up_f[:, 19:22], np.zeros((4, 3), dtype=np.float32))

    def test_mixed_16_and_22_scalar_chunks_all_formats(self):
        rng = np.random.default_rng(42)
        base_feats = [0 * SL.CELLS + 1, 6 * SL.CELLS + 2, 12 * SL.CELLS + 3, L.LV_WATER * SL.CELLS + 4]
        act_arr, n_act = _pack_active(base_feats)

        with tempfile.TemporaryDirectory() as tmp:
            d16 = os.path.join(tmp, "gen_s16")
            d22 = os.path.join(tmp, "gen_s22")

            # 1. MSTP (t1/)
            r16 = np.zeros(2, dtype=SL.REC_DTYPE_S16)
            r16["n_active"] = n_act
            r16["active"] = act_arr
            r16["visits"] = 20
            r16["target"] = 0.5
            r16["turn"] = [0, 7]
            r16["scalars"] = rng.uniform(0.1, 0.8, size=(2, 16)).astype(np.float32)
            r16["scalars"][0, 12] = 1.0
            r16["scalars"][1, 12] = 23.0 / 30.0
            _write_chunk(os.path.join(d16, "t1", "chunk_0000.bin"), b"MSTP", 1, r16)

            r22 = np.zeros(2, dtype=SL.REC_DTYPE)
            r22["n_active"] = n_act
            r22["active"] = act_arr
            r22["visits"] = 30
            r22["target"] = 0.7
            r22["turn"] = [3, 12]
            r22["scalars"] = rng.uniform(0.1, 0.8, size=(2, 22)).astype(np.float32)
            r22["scalars"][0, 16:22] = [1.0, 2.0 / 3.0, 1.0, 1.0 / 3.0, 1.0, 1.0]
            r22["scalars"][1, 16:22] = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0, 0.0, 1.0]
            _write_chunk(os.path.join(d22, "t1", "chunk_0000.bin"), b"MSTP", 1, r22)

            recs, _, nf = SL.load_chunks([os.path.join(d16, "t1"), os.path.join(d22, "t1")], n_scalars=22)
            self.assertEqual(nf, 2)
            self.assertEqual(len(recs), 4)
            self.assertEqual(recs["scalars"].shape, (4, 22))
            np.testing.assert_array_equal(recs["scalars"][:2, :16], r16["scalars"])
            np.testing.assert_array_equal(recs["scalars"][:2, 16], [0.0, 0.0])
            np.testing.assert_allclose(recs["scalars"][:2, 17:19], np.float32(1.0 / 3.0), atol=0)
            np.testing.assert_array_equal(recs["scalars"][:2, 19:22], 0.0)
            np.testing.assert_array_equal(recs["scalars"][2:], r22["scalars"])

            # Loading into n_scalars=16 slices 22-scalar chunks cleanly
            recs16, _, _ = SL.load_chunks([os.path.join(d16, "t1"), os.path.join(d22, "t1")], n_scalars=16)
            self.assertEqual(recs16["scalars"].shape, (4, 16))
            np.testing.assert_array_equal(recs16["scalars"][:2], r16["scalars"])
            np.testing.assert_array_equal(recs16["scalars"][2:], r22["scalars"][:, :16])

            # 2. MLT2 + MLTK + MLTO (t2/)
            t16 = np.zeros(2, dtype=L.T2_DTYPE_S16)
            t16["rn"] = n_act
            t16["nn"] = n_act
            t16["sink"] = 1
            t16["kids"] = 1
            t16["turn"] = [0, 4]
            t16["n"] = 10.0
            t16["q"] = 0.5
            t16["ract"] = act_arr
            t16["nact"] = act_arr
            t16["rscal"] = r16["scalars"]
            t16["nscal"] = r16["scalars"]
            k16 = np.zeros(2, dtype=L.KID_DTYPE)
            k16["cell"] = [1, 2]
            k16["slot"] = [0, 3]
            k16["n"] = 5.0
            k16["q"] = 0.5
            o16 = np.zeros(2, dtype=L.OLD_DTYPE_S16)
            o16["rn"] = n_act
            o16["nn"] = n_act
            o16["ract"] = act_arr
            o16["nact"] = act_arr
            o16["rscal"] = r16["scalars"]
            o16["nscal"] = r16["scalars"]
            _write_chunk(os.path.join(d16, "t2", "chunk_0000.bin"), b"MLT2", 1, t16)
            _write_chunk(os.path.join(d16, "t2", "chunk_0000.kids"), b"MLTK", 1, k16)
            _write_chunk(os.path.join(d16, "t2", "chunk_0000.old"), b"MLTO", 1, o16)

            t22 = np.zeros(2, dtype=L.T2_DTYPE)
            t22["rn"] = n_act
            t22["nn"] = n_act
            t22["sink"] = 1
            t22["kids"] = 1
            t22["turn"] = [2, 9]
            t22["n"] = 10.0
            t22["q"] = 0.6
            t22["ract"] = act_arr
            t22["nact"] = act_arr
            t22["rscal"] = r22["scalars"]
            t22["nscal"] = r22["scalars"]
            o22 = np.zeros(2, dtype=L.OLD_DTYPE)
            o22["rn"] = n_act
            o22["nn"] = n_act
            o22["ract"] = act_arr
            o22["nact"] = act_arr
            o22["rscal"] = r22["scalars"]
            o22["nscal"] = r22["scalars"]
            _write_chunk(os.path.join(d22, "t2", "chunk_0000.bin"), b"MLT2", 1, t22)
            _write_chunk(os.path.join(d22, "t2", "chunk_0000.kids"), b"MLTK", 1, k16)
            _write_chunk(os.path.join(d22, "t2", "chunk_0000.old"), b"MLTO", 1, o22)

            for min_turns in (0, 1):
                tr, tk, to = L.load_t2([d16, d22], old=True, min_turns=min_turns, n_scalars=22)
                self.assertEqual(tr["rscal"].shape, (4, 22))
                self.assertEqual(tr["nscal"].shape, (4, 22))
                self.assertEqual(to["rscal"].shape, (4, 22))
                np.testing.assert_array_equal(tr["rscal"][:2, 16], [1.0, 0.0])
                np.testing.assert_array_equal(tr["nscal"][:2, 16], [1.0, 0.0])
                np.testing.assert_allclose(tr["nscal"][:2, 17:19], np.float32(1.0 / 3.0), atol=0)
                np.testing.assert_array_equal(tr["nscal"][:2, 19:22], 0.0)
                np.testing.assert_array_equal(tr["rscal"][2:], t22["rscal"])
                np.testing.assert_array_equal(to["rscal"][:2, 16], [0.0, 0.0])
                np.testing.assert_array_equal(to["nscal"][:2, 16], [0.0, 0.0])
                np.testing.assert_array_equal(to["rscal"][2:], o22["rscal"])

            # 3. MLTE (t1e/) — BOTH load_energy AND ESet.from_dirs memmap path!
            e16 = np.zeros(3, dtype=L.E_DTYPE_S16)
            e16["kind"] = [0, 1, 1]
            e16["n_active"] = n_act
            e16["active"] = act_arr
            e16["visits"] = [100.0, 60.0, 40.0]
            e16["q"] = [0.5, 0.6, 0.4]
            e16["sv"] = [np.nan, 0.55, 0.45]
            e16["prior"] = [1.0, 0.5, 0.5]
            e16["scalars"] = rng.uniform(0.1, 0.8, size=(3, 16)).astype(np.float32)
            e16["scalars"][0, 12] = 1.0  # turn 0
            e16["scalars"][1, 12] = 1.0  # turn 0
            e16["scalars"][2, 12] = 25.0 / 30.0  # turn > 0
            _write_chunk(os.path.join(d16, "t1e", "chunk_0000.bin"), b"MLTE", 2, e16)

            e22 = np.zeros(3, dtype=L.E_DTYPE)
            e22["kind"] = [0, 1, 1]
            e22["n_active"] = n_act
            e22["active"] = act_arr
            e22["visits"] = [100.0, 70.0, 30.0]
            e22["q"] = [0.5, 0.7, 0.3]
            e22["sv"] = [np.nan, 0.65, 0.35]
            e22["prior"] = [1.0, 0.5, 0.5]
            e22["scalars"] = rng.uniform(0.1, 0.8, size=(3, 22)).astype(np.float32)
            e22["scalars"][:, 16:22] = [0.0, 2.0 / 3.0, 1.0 / 3.0, -1.0 / 3.0, 1.0, 0.0]
            _write_chunk(os.path.join(d22, "t1e", "chunk_0000.bin"), b"MLTE", 2, e22)

            el = L.load_energy([d16, d22], n_scalars=22)
            self.assertEqual(el["scalars"].shape, (6, 22))
            np.testing.assert_array_equal(el["scalars"][:3, 16], [0.0, 0.0, 0.0])
            np.testing.assert_allclose(el["scalars"][:3, 17:19], np.float32(1.0 / 3.0), atol=0)
            np.testing.assert_array_equal(el["scalars"][:3, 19:22], 0.0)
            np.testing.assert_array_equal(el["scalars"][3:], e22["scalars"])

            es, _, _ = L.ESet.from_dirs([d16, d22], self.dev, n_scalars=22)
            self.assertIsNotNone(es._mms)  # zero-copy memmap active across mixed 16/22 chunks!
            _, es_scal = es.planes_scal_cpu(torch.arange(6, dtype=torch.int64))
            self.assertEqual(tuple(es_scal.shape), (6, 22))
            np.testing.assert_array_equal(es_scal.numpy(), el["scalars"])

            # Verify 16-scalar ESet.from_dirs also works on mixed chunks
            es16, _, _ = L.ESet.from_dirs([d16, d22], self.dev, n_scalars=16)
            _, es16_scal = es16.planes_scal_cpu(torch.arange(6, dtype=torch.int64))
            self.assertEqual(tuple(es16_scal.shape), (6, 16))
            np.testing.assert_array_equal(es16_scal.numpy()[:3], e16["scalars"])
            np.testing.assert_array_equal(es16_scal.numpy()[3:], e22["scalars"][:, :16])

    def test_surgery_posnet_hex_and_opt_step(self):
        """Test add_mp_scalars surgery on synthetic 16-scalar PosNet (with & without hex_planes),
        opt.pt widening + 1 AdamW step, refusal to double-widen, and refusal to mutate --src."""
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            for hex_planes in (False, True):
                torch.manual_seed(11 + int(hex_planes))
                net16 = L.build_t1("pos:16x2", hex_planes=hex_planes, n_scalars=16).to(self.dev)
                t2_16 = L.T2Net(16, 12, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True, n_scalars=16).to(self.dev)
                trunk16 = L.Trunk(net16).to(self.dev)

                # Run 2 synthetic optimizer steps so AdamW state (exp_avg, exp_avg_sq) is populated and non-zero.
                main_named = [(f"t2.{n}", p) for n, p in t2_16.named_parameters()] + [(f"net1.{n}", p) for n, p in net16.named_parameters()]
                groups, g_names, g_shapes, _ = L._build_opt_groups([("main", main_named, 1e-3)], 1e-4, True)
                opt16 = torch.optim.AdamW(groups, lr=1e-3, weight_decay=1e-4)
                for _ in range(2):
                    x = torch.randn(4, SL.SPARSE_DIM + 16)
                    h, v1 = trunk16(x)
                    lg, vl, v2, ex = t2_16(h, x)
                    loss = (v1.pow(2).mean() + lg.pow(2).mean() + vl.pow(2).mean() + v2.pow(2).mean() + ex.pow(2).mean())
                    opt16.zero_grad()
                    loss.backward()
                    opt16.step()
                net16.eval()
                t2_16.eval()

                with tempfile.TemporaryDirectory() as tmp:
                    src = os.path.join(tmp, "s16")
                    dst = os.path.join(tmp, "s22")
                    os.makedirs(src)
                    torch.save(net16.state_dict(), os.path.join(src, "net.pt"))
                    torch.save(t2_16.state_dict(), os.path.join(src, "t2.pt"))
                    compat16 = L._opt_compat_dict(
                        g_names, g_shapes, 1e-3, 1e-4, True, True, (1.0, 1.0, 1.0), False, False, L._bn_stats_crc(net16, t2_16)
                    )
                    torch.save({"compat": compat16, "state_dict": opt16.state_dict()}, os.path.join(src, "opt.pt"))
                    L.export_onnx(trunk16, t2_16, src, self.dev, lview_v2=True, n_scalars=16)
                    # Simulate legacy checkpoint WITHOUT "n_scalars" in meta.json / lattice.json!
                    with open(os.path.join(src, "lattice.json")) as f:
                        lat = json.load(f)
                    lat.pop("n_scalars", None)
                    with open(os.path.join(src, "lattice.json"), "w") as f:
                        json.dump(lat, f)
                    meta = {
                        "t1_arch": "pos:16x2",
                        "arch": "12x2",
                        "lview": True,
                        "lview_v2": True,
                        "norm": "bn",
                        "sparse_planes": 26,
                        "gpool": True,
                        "gpool_se": True,
                        "hex_planes": hex_planes,
                        "kid_move_gather": True,
                        "energy_arch": "conv3x3_pool",
                    }
                    with open(os.path.join(src, "meta.json"), "w") as f:
                        json.dump(meta, f)

                    # Legacy checkpoint without "n_scalars" defaults to 16
                    self.assertEqual(L.n_scalars_of(os.path.join(src, "net.pt")), 16)
                    self.assertEqual(L.n_scalars_of(os.path.join(src, "t2.pt")), 16)

                    # Refuse in-place mutation without --in-place
                    with self.assertRaises(ValueError):
                        AMP.upgrade_checkpoint(src, dst_dir=src, in_place=False)

                    # Run out-of-place surgery + verify
                    res = AMP.upgrade_checkpoint(src, dst_dir=dst, verify=True, tol=1e-6)
                    self.assertEqual(res["n_scalars"], 22)
                    self.assertLessEqual(res["verify"]["max_pytorch_fp64_diff"], 1e-12)
                    self.assertLessEqual(res["verify"]["max_pytorch_fp32_prob_diff"], 1e-6)
                    self.assertLessEqual(res["verify"]["max_onnx_diff"], 1e-6)

                    # Check meta.json & lattice.json saved n_scalars=22 and bootstrap_match_equity=True
                    with open(os.path.join(dst, "meta.json")) as f:
                        dm = json.load(f)
                        self.assertEqual(dm["n_scalars"], 22)
                        self.assertTrue(dm["bootstrap_match_equity"])
                    with open(os.path.join(dst, "lattice.json")) as f:
                        dl = json.load(f)
                        self.assertEqual(dl["n_scalars"], 22)
                        self.assertTrue(dl["bootstrap_match_equity"])
                    self.assertEqual(L.n_scalars_of(os.path.join(dst, "net.pt")), 22)

                    # Trained learner export_onnx NEVER sets bootstrap_match_equity (hands over to native 22-scalar equity)
                    reexport_dir = os.path.join(tmp, "reexport_trained")
                    os.makedirs(reexport_dir)
                    net22_eval = L.build_t1("pos:16x2", hex_planes=hex_planes, n_scalars=22).to(self.dev).eval()
                    net22_eval.load_state_dict(torch.load(os.path.join(dst, "net.pt"), map_location="cpu", weights_only=False))
                    t2_22_eval = L.T2Net(16, 12, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True, n_scalars=22).to(self.dev).eval()
                    t2_22_eval.load_state_dict(torch.load(os.path.join(dst, "t2.pt"), map_location="cpu", weights_only=False))
                    L.export_onnx(L.Trunk(net22_eval).eval(), t2_22_eval, reexport_dir, self.dev, lview_v2=True, n_scalars=22)
                    with open(os.path.join(reexport_dir, "lattice.json")) as f:
                        re_lat = json.load(f)
                    self.assertFalse(re_lat.get("bootstrap_match_equity", False))

                    # Refuse double-widening
                    with self.assertRaises(ValueError):
                        AMP.upgrade_checkpoint(dst, dst_dir=os.path.join(tmp, "s22_again"))

                    # Verify opt.pt exp_avg=0.0 and exp_avg_sq cloned from sc[12] (turns_left), AND 1 optimizer step!
                    net22 = L.build_t1("pos:16x2", hex_planes=hex_planes, n_scalars=22).to(self.dev)
                    net22.load_state_dict(torch.load(os.path.join(dst, "net.pt"), map_location="cpu", weights_only=False))
                    t2_22 = L.T2Net(16, 12, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True, n_scalars=22).to(self.dev)
                    t2_22.load_state_dict(torch.load(os.path.join(dst, "t2.pt"), map_location="cpu", weights_only=False))
                    trunk22 = L.Trunk(net22).to(self.dev)

                    mn22 = [(f"t2.{n}", p) for n, p in t2_22.named_parameters()] + [(f"net1.{n}", p) for n, p in net22.named_parameters()]
                    g22, gn22, gs22, _ = L._build_opt_groups([("main", mn22, 1e-3)], 1e-4, True)
                    opt22 = torch.optim.AdamW(g22, lr=1e-3, weight_decay=1e-4)
                    compat22 = L._opt_compat_dict(
                        gn22, gs22, 1e-3, 1e-4, True, True, (1.0, 1.0, 1.0), False, False, L._bn_stats_crc(net22, t2_22)
                    )
                    loaded, msg = L._try_load_opt_init(opt22, os.path.join(dst, "opt.pt"), compat22, self.dev)
                    self.assertTrue(loaded, msg)

                    # Check exact exp_avg & exp_avg_sq slices on both widened params
                    st_net = opt22.state[net22.stem[0].weight]
                    self.assertEqual(float(st_net["exp_avg"][:, 27:33].abs().max().item()), 0.0)
                    torch.testing.assert_close(
                        st_net["exp_avg_sq"][:, 27:33],
                        st_net["exp_avg_sq"][:, 26:27].expand(-1, 6, -1, -1),
                        rtol=0,
                        atol=0,
                    )
                    st_t2 = opt22.state[t2_22.inp[0].weight]
                    t2_ins = 16 + 26 + 16
                    t2_tl = 16 + 26 + 12
                    self.assertEqual(float(st_t2["exp_avg"][:, t2_ins : t2_ins + 6].abs().max().item()), 0.0)
                    torch.testing.assert_close(
                        st_t2["exp_avg_sq"][:, t2_ins : t2_ins + 6],
                        st_t2["exp_avg_sq"][:, t2_tl : t2_tl + 1].expand(-1, 6, -1, -1),
                        rtol=0,
                        atol=0,
                    )

                    # Run 1 actual optimizer step on the surgeried 22-scalar checkpoint!
                    net22.train()
                    t2_22.train()
                    x22 = torch.randn(4, SL.SPARSE_DIM + 22)
                    h22, v1_22 = trunk22(x22)
                    lg22, vl22, v2_22, ex22 = t2_22(h22, x22)
                    loss22 = v1_22.pow(2).mean() + lg22.pow(2).mean() + vl22.pow(2).mean() + v2_22.pow(2).mean() + ex22.pow(2).mean()
                    opt22.zero_grad()
                    loss22.backward()
                    opt22.step()
                    self.assertTrue(torch.isfinite(net22.stem[0].weight).all())
                    self.assertTrue(torch.isfinite(t2_22.inp[0].weight).all())
                    # New MP weights should now be non-zero after 1 gradient step!
                    self.assertGreater(float(net22.stem[0].weight[:, 27:33].abs().max().item()), 0.0)
                    self.assertGreater(float(t2_22.inp[0].weight[:, t2_ins : t2_ins + 6].abs().max().item()), 0.0)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved


class TestWarmupMpEquity(unittest.TestCase):
    def setUp(self):
        self.dev = torch.device("cpu")

    def test_match_equity_xy_all_9_pairs(self):
        """Exact analytical match_equity(x, y, board_p) across all 9 (x, y) in {1, 2, 3}^2,
        matching crates/games/minions/src/game.rs::match_equity (f = 0.5)."""
        expected_ab = {
            (1, 1): (1.0, 0.0),
            (1, 2): (1.0, 0.5),
            (1, 3): (1.0, 0.75),
            (2, 1): (0.5, 0.0),
            (2, 2): (0.75, 0.25),
            (2, 3): (0.875, 0.5),
            (3, 1): (0.25, 0.0),
            (3, 2): (0.5, 0.125),
            (3, 3): (0.6875, 0.3125),
        }
        probs = [0.0, 0.17, 0.5, 0.83, 1.0]
        for (x, y), (a_exp, b_exp) in expected_ab.items():
            a, b = WMP.match_equity_ab(x, y)
            self.assertAlmostEqual(a, a_exp, places=15)
            self.assertAlmostEqual(b, b_exp, places=15)
            for p in probs:
                want = b_exp + (a_exp - b_exp) * p
                got_f = WMP.match_equity_xy(x, y, p)
                self.assertAlmostEqual(got_f, want, places=15)
                # Zero-sum symmetry: E(x, y, p) + E(y, x, 1 - p) == 1.0
                sym = WMP.match_equity_xy(y, x, 1.0 - p)
                self.assertAlmostEqual(got_f + sym, 1.0, places=15)

        # Exact identity for (1, 1)
        p_arr = np.array(probs, dtype=np.float64)
        np.testing.assert_array_equal(WMP.match_equity_xy(1, 1, p_arr), p_arr)

        # Batched NumPy and PyTorch tensor evaluation across all 9 pairs
        xs = np.array([xy[0] for xy in WMP.MP_PAIRS_ALL], dtype=np.int64)
        ys = np.array([xy[1] for xy in WMP.MP_PAIRS_ALL], dtype=np.int64)
        ps = np.linspace(0.1, 0.9, len(WMP.MP_PAIRS_ALL), dtype=np.float64)
        want_vec = np.array(
            [expected_ab[(int(x), int(y))][1] + (expected_ab[(int(x), int(y))][0] - expected_ab[(int(x), int(y))][1]) * p for x, y, p in zip(xs, ys, ps)],
            dtype=np.float64,
        )
        got_np = WMP.match_equity_xy(xs, ys, ps)
        np.testing.assert_allclose(got_np, want_vec, rtol=0, atol=1e-15)

        got_pt = WMP.match_equity_xy(
            torch.from_numpy(xs),
            torch.from_numpy(ys),
            torch.from_numpy(ps).float(),
        )
        np.testing.assert_allclose(got_pt.numpy(), want_vec.astype(np.float32), rtol=0, atol=1e-6)

        # Boundary conditions
        self.assertEqual(WMP.match_equity_xy(0, 2, 0.3), 1.0)
        self.assertEqual(WMP.match_equity_xy(2, 0, 0.7), 0.0)

    def test_mp_scalar_encoding_matches_rust(self):
        """Bit-for-bit f32 match against crates/games/minions/src/steps.rs::write_mp_scalars:
        sc[16]=spawn_locked, sc[17]=x/3, sc[18]=y/3, sc[19]=(y-x)/3, sc[20]=(x>1), sc[21]=(y>1)."""
        for spawn_locked in (0, 1):
            for x in (1, 2, 3):
                for y in (1, 2, 3):
                    want = np.array(
                        [
                            np.float32(spawn_locked),
                            np.float32(x) / np.float32(3.0),
                            np.float32(y) / np.float32(3.0),
                            (np.float32(y) - np.float32(x)) / np.float32(3.0),
                            np.float32(1.0 if x > 1 else 0.0),
                            np.float32(1.0 if y > 1 else 0.0),
                        ],
                        dtype=np.float32,
                    )
                    got_np = WMP.encode_mp_scalars_np(x, y, spawn_locked=spawn_locked)
                    got_pt = WMP.encode_mp_scalars_torch(x, y, spawn_locked=spawn_locked).numpy()
                    np.testing.assert_array_equal(got_np.view(np.uint32), want.view(np.uint32))
                    np.testing.assert_array_equal(got_pt.view(np.uint32), want.view(np.uint32))

        # Verify overwrite_mp_scalars_dense preserves planes + sc[0..17] (including spawn_locked sc[16])
        # when spawn_locked=None, and writes exact sc[17..22]; explicit spawn_locked writes sc[16..22].
        x_dense = torch.randn(5, SL.SPARSE_DIM + SL.N_SCALARS, dtype=torch.float32)
        orig_sl = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        x_dense[:, SL.SPARSE_DIM + 16] = orig_sl
        xs = torch.tensor([1, 1, 2, 3, 2], dtype=torch.long)
        ys = torch.tensor([1, 3, 1, 2, 3], dtype=torch.long)
        x_out = WMP.overwrite_mp_scalars_dense(x_dense, xs, ys)
        torch.testing.assert_close(x_out[:, : SL.SPARSE_DIM + 17], x_dense[:, : SL.SPARSE_DIM + 17], rtol=0, atol=0)
        want_batch = WMP.encode_mp_scalars_np(xs.numpy(), ys.numpy(), spawn_locked=0)
        np.testing.assert_array_equal(
            x_out[:, SL.SPARSE_DIM + 17 :].numpy().view(np.uint32),
            want_batch[:, 1:].view(np.uint32),
        )
        x_out_sl = WMP.overwrite_mp_scalars_dense(x_dense, xs, ys, spawn_locked=0)
        np.testing.assert_array_equal(
            x_out_sl[:, SL.SPARSE_DIM + 16 :].numpy().view(np.uint32),
            want_batch.view(np.uint32),
        )

    def test_root_board_disjoint_split(self):
        """Verify train/holdout split is strictly root-board-disjoint across BOTH T1 and T2."""
        rng = np.random.default_rng(99)
        n_roots = 80
        t1_r = np.zeros(n_roots, dtype=SL.REC_DTYPE)
        t2_r = np.zeros(n_roots * 2, dtype=L.T2_DTYPE)
        for i in range(n_roots):
            feats = sorted(set(int(x) for x in rng.choice(12 * SL.CELLS, size=10, replace=False)))
            feats.append(L.LV_WATER * SL.CELLS + (i % SL.CELLS))
            act, n_act = _pack_active(sorted(set(feats)))
            sc = rng.uniform(0.0, 1.0, size=22).astype(np.float32)
            t1_r[i]["n_active"] = n_act
            t1_r[i]["active"] = act
            t1_r[i]["scalars"] = sc
            for rep in range(2):
                j = i * 2 + rep
                t2_r[j]["rn"] = n_act
                t2_r[j]["ract"] = act
                t2_r[j]["rscal"] = sc.copy()
                # Perturb T2-only scalars sc[13..16]; root key MUST still match T1!
                t2_r[j]["rscal"][13] = float(rep)
        k1 = WMP._root_board_keys(t1_r["active"], t1_r["n_active"], t1_r["scalars"])
        k2 = WMP._root_board_keys(t2_r["ract"], t2_r["rn"], t2_r["rscal"])
        # Every T2 root key matches its corresponding T1 turn-start board key
        np.testing.assert_array_equal(k2[0::2], k1)
        np.testing.assert_array_equal(k2[1::2], k1)
        tr1, ho1, tr2, ho2 = WMP._split_root_disjoint(k1, k2, max_t1=500, max_t2=500, rng=rng)
        self.assertGreater(len(tr1), 0)
        self.assertGreater(len(ho1), 0)
        self.assertGreater(len(tr2), 0)
        self.assertGreater(len(ho2), 0)
        tr_roots = set(k1[tr1].tolist()) | set(k2[tr2].tolist())
        ho_roots = set(k1[ho1].tolist()) | set(k2[ho2].tolist())
        self.assertEqual(len(tr_roots & ho_roots), 0)

    def test_warmup_mp_equity_end_to_end_cpu(self):
        """End-to-end CPU warmup_mp_equity.py on a synthetic 22-scalar PosNet + T2Net checkpoint:
        verifies MP MAE < 0.015, 1-pt drift < 0.008, policy KL < 0.005, ONNX CPU parity <= 1e-5,
        BN stats frozen, spawn_locked weights untouched, opt.pt omitted, and bootstrap_match_equity=false."""
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            torch.manual_seed(123)
            rng = np.random.default_rng(123)

            net = L.build_t1("pos:16x2", hex_planes=False, n_scalars=22).to(self.dev)
            t2 = L.T2Net(
                16,
                24,
                2,
                lview=True,
                energy_arch="conv3x3_pool",
                kid_move_gather=True,
                kid_adv=True,
                n_scalars=22,
                lv_slots=L.LV_SLOTS,
            ).to(self.dev)
            trunk = L.Trunk(net, update_unused_head_bn=False).to(self.dev)

            # Build synthetic 1-point T1 and T2 datasets with diverse board strengths (so p_t spans [0.15, 0.85])
            n_t1 = 2000
            n_t2 = 2000
            t1_recs = np.zeros(n_t1, dtype=SL.REC_DTYPE)
            t2_recs = np.zeros(n_t2, dtype=L.T2_DTYPE)
            kid_rows = []

            for i in range(n_t1):
                strength = float(rng.uniform(-1.0, 1.0))
                n_me = int(rng.integers(2, 6)) if strength >= 0 else int(rng.integers(1, 3))
                n_opp = int(rng.integers(1, 3)) if strength >= 0 else int(rng.integers(2, 6))
                feats = set()
                for _ in range(n_me):
                    feats.add(int(rng.integers(0, 6)) * SL.CELLS + int(rng.integers(0, SL.CELLS)))
                for _ in range(n_opp):
                    feats.add(int(rng.integers(6, 12)) * SL.CELLS + int(rng.integers(0, SL.CELLS)))
                feats.add(L.LV_WATER * SL.CELLS + int(rng.integers(0, SL.CELLS)))
                act_arr, n_act = _pack_active(sorted(feats))
                sc = np.zeros(22, dtype=np.float32)
                sc[:13] = rng.uniform(0.0, 0.8, size=13).astype(np.float32)
                sc[0] = np.float32(0.5 + 0.4 * strength)  # correlates with win prob
                sc[1] = np.float32(0.5 - 0.4 * strength)
                sc[12] = np.float32(rng.uniform(0.2, 1.0))
                sc[16:22] = WMP.encode_mp_scalars_np(1, 1, spawn_locked=0)
                t1_recs[i]["n_active"] = n_act
                t1_recs[i]["active"] = act_arr
                t1_recs[i]["stage"] = 0
                t1_recs[i]["visits"] = 20
                t1_recs[i]["target"] = float(1.0 / (1.0 + np.exp(-1.6 * strength)))
                t1_recs[i]["turn"] = int(rng.integers(1, 15))
                t1_recs[i]["scalars"] = sc

            for i in range(n_t2):
                src_i = i % n_t1
                r_act = t1_recs[src_i]["active"]
                r_n = int(t1_recs[src_i]["n_active"])
                n_feats = set(int(x) for x in r_act[:r_n])
                n_feats.add(L.LV_FATE * SL.CELLS + int(rng.integers(0, SL.CELLS)))
                n_act_arr, n_act = _pack_active(sorted(n_feats))

                sc_r = t1_recs[src_i]["scalars"].copy()
                # Include a few turn-0 spawn_locked=1 rows to verify sc[16] is preserved & its weight stays 0
                if i % 50 == 0:
                    sc_r[16] = 1.0
                sc_n = sc_r.copy()
                sc_n[13] = 1.0  # stage flag in T2 node

                t2_recs[i]["rn"] = r_n
                t2_recs[i]["nn"] = n_act
                t2_recs[i]["stage"] = 1
                t2_recs[i]["sink"] = 1
                t2_recs[i]["turn"] = t1_recs[src_i]["turn"]
                t2_recs[i]["n"] = 30.0
                t2_recs[i]["q"] = t1_recs[src_i]["target"]
                t2_recs[i]["ract"] = r_act
                t2_recs[i]["nact"] = n_act_arr
                t2_recs[i]["rscal"] = sc_r
                t2_recs[i]["nscal"] = sc_n

                cells_used = sorted(rng.choice(SL.CELLS, size=3, replace=False))
                slots_used = sorted(rng.choice(np.arange(L.LV_MOVE_OFF, L.LV_MOVE_OFF + 4), size=3, replace=False))
                t2_recs[i]["kids"] = len(cells_used) * len(slots_used)
                for c0 in cells_used:
                    for sl_idx in slots_used:
                        k = np.zeros(1, dtype=L.KID_DTYPE)[0]
                        k["cell"] = int(c0)
                        k["slot"] = int(sl_idx)
                        k["n"] = float(rng.uniform(2.0, 15.0))
                        k["q"] = float(np.clip(t1_recs[src_i]["target"] + rng.uniform(-0.04, 0.04), 0.08, 0.92))
                        kid_rows.append(k)
            t2_kids = np.array(kid_rows, dtype=L.KID_DTYPE)

            # Briefly train the synthetic teacher on 1-pt targets + non-uniform policy + real-scale energy
            # (board10 conv3x3_pool energy has std ~15, range ~[-20, +30]).
            with torch.no_grad():
                nn.init.normal_(t2.kid.weight[: t2.slots], std=0.15)
                nn.init.normal_(t2.kid.bias[: t2.slots], std=0.3)
                nn.init.normal_(t2.kid.weight[t2.slots :], std=0.05)
                nn.init.zeros_(t2.kid.bias[t2.slots :])
            ds1_tmp = SL.SparseSet(t1_recs, self.dev)
            ds2_tmp = L.T2Set(t2_recs, t2_kids, self.dev, slots=t2.slots)
            y1_tmp = torch.from_numpy(t1_recs["target"].astype(np.float32))
            opt_pre = torch.optim.AdamW(list(net.parameters()) + list(t2.parameters()), lr=2e-3)
            net.train()
            t2.train()
            for _ in range(20):
                idx = torch.randint(0, n_t1, (64,))
                xb = ds1_tmp.dense(idx)
                h = trunk.forward_trunk(xb)
                vn, vp = t2.forward_root(h, xb)
                rx = ds2_tmp.rx(idx)
                nx = ds2_tmp.nx(idx)
                h2 = trunk.forward_trunk(rx)
                lg, vl, v2_n, ex = t2(h2, nx)
                rec_of, kid = ds2_tmp.batch(idx)
                flat = ds2_tmp.kflat[kid].long()
                kcell = ds2_tmp.kcell[kid].long()
                group = rec_of * SL.CELLS + kcell
                lp = L.group_log_softmax(lg[rec_of, flat].float(), group, len(idx) * SL.CELLS)
                kn = ds2_tmp.kn[kid].float()
                ktot = torch.zeros(len(idx) * SL.CELLS).index_add_(0, group, kn)
                w_p = kn / ktot[group].clamp(min=1e-6)
                l_pol = -(w_p * lp).sum() / max(1, len(idx))
                e_tgt = 2.0 * y1_tmp[idx] - 1.0
                loss = (
                    F.binary_cross_entropy_with_logits(vn, y1_tmp[idx])
                    + F.binary_cross_entropy_with_logits(vp, y1_tmp[idx])
                    + F.binary_cross_entropy_with_logits(v2_n, y1_tmp[idx])
                    + F.binary_cross_entropy_with_logits(vl[rec_of, flat], ds2_tmp.kq[kid].float())
                    + 0.5 * l_pol
                    + 0.2 * F.mse_loss(ex[:, 1], e_tgt)
                )
                opt_pre.zero_grad()
                loss.backward()
                opt_pre.step()
            t2.last_y = None

            # Scale ehead final linear layer by 25x so teacher energy matches real board10 scale (std ~15, var ~225).
            with torch.no_grad():
                t2.ehead.mlp[-1].weight.mul_(25.0)
                t2.ehead.mlp[-1].bias.mul_(25.0)
                net.stem[0].weight[:, 27:33].zero_()
                t2_ins = 16 + SL.SPARSE_PLANES + SL.N_SCALARS_S16
                t2.inp[0].weight[:, t2_ins : t2_ins + 6].zero_()
            net.eval()
            t2.eval()

            with tempfile.TemporaryDirectory() as tmp:
                src = os.path.join(tmp, "ckpt_src")
                dst = os.path.join(tmp, "ckpt_warm")
                data_dir = os.path.join(tmp, "data_gen0")
                os.makedirs(src)

                torch.save(net.state_dict(), os.path.join(src, "net.pt"))
                torch.save(t2.state_dict(), os.path.join(src, "t2.pt"))
                # Add a dummy opt.pt in src to verify warmup_mp_equity NEVER copies opt.pt
                torch.save({"dummy": True}, os.path.join(src, "opt.pt"))
                L.export_onnx(trunk, t2, src, self.dev, t1_node=True, lview_v2=True, n_scalars=22, lv_slots=L.LV_SLOTS)
                with open(os.path.join(src, "lattice.json")) as f:
                    lat_src = json.load(f)
                lat_src["bootstrap_match_equity"] = True
                with open(os.path.join(src, "lattice.json"), "w") as f:
                    json.dump(lat_src, f)
                meta_src = {
                    "t1_arch": "pos:16x2",
                    "arch": "24x2",
                    "lview": True,
                    "lview_v2": True,
                    "t1_node": True,
                    "norm": "bn",
                    "sparse_planes": 26,
                    "n_scalars": 22,
                    "lv_slots": L.LV_SLOTS,
                    "gpool": True,
                    "gpool_se": True,
                    "kid_move_gather": True,
                    "kid_adv": True,
                    "energy_arch": "conv3x3_pool",
                    "bootstrap_match_equity": True,
                }
                with open(os.path.join(src, "meta.json"), "w") as f:
                    json.dump(meta_src, f)

                _write_chunk(os.path.join(data_dir, "t1", "chunk_0000.bin"), b"MSTP", 1, t1_recs)
                _write_chunk(os.path.join(data_dir, "t2", "chunk_0000.bin"), b"MLT2", 1, t2_recs)
                _write_chunk(os.path.join(data_dir, "t2", "chunk_0000.kids"), b"MLTK", 1, t2_kids)

                # Refuse in-place mutation or overlapping/nested --src and --dst
                with self.assertRaises(ValueError):
                    WMP.warmup_checkpoint(src, src, [data_dir], device="cpu", steps=2)
                with self.assertRaises(ValueError):
                    WMP.warmup_checkpoint(src, os.path.join(src, "nested"), [data_dir], device="cpu", steps=2)
                with self.assertRaises(ValueError):
                    WMP.warmup_checkpoint(src, os.path.dirname(src), [data_dir], device="cpu", steps=2)

                # Compute pre-warmup MP MAE on (1, 3) to confirm it starts large (> 0.15)
                with torch.no_grad():
                    x_chk = ds1_tmp.dense(torch.arange(64))
                    h_chk = trunk.forward_trunk(x_chk)
                    p_1pt = torch.sigmoid(t2.forward_root(h_chk, x_chk)[0])
                    pre_mae_13 = float((p_1pt - WMP.match_equity_xy(1, 3, p_1pt)).abs().mean().item())
                    self.assertGreater(pre_mae_13, 0.15)

                # Run end-to-end warmup_mp_equity CLI on CPU (--device cpu --steps 300 --verify)
                WMP.main(
                    [
                        "--src",
                        src,
                        "--dst",
                        dst,
                        "--data",
                        data_dir,
                        "--device",
                        "cpu",
                        "--steps",
                        "300",
                        "--batch",
                        "128",
                        "--lr",
                        "2.0e-3",
                        "--mp-lr-mult",
                        "6.0",
                        "--anchor-1pt-frac",
                        "0.33",
                        "--policy-kl-weight",
                        "1.0",
                        "--energy-mse-weight",
                        "0.5",
                        "--feat-anchor-weight",
                        "0.25",
                        "--seed",
                        "42",
                        "--verify",
                    ]
                )

                with open(os.path.join(dst, "lattice.json")) as f:
                    lat_dst = json.load(f)
                with open(os.path.join(dst, "meta.json")) as f:
                    meta_dst = json.load(f)
                rep = meta_dst["mp_warmup"]["verify"]
                self.assertIsNotNone(rep)
                # Teacher energy variance calibration detected real-scale energy
                self.assertGreater(meta_dst["mp_warmup"]["energy_var"], 20.0)
                # MP MAE drops sharply to < 0.015 (including t2_v_kid)
                self.assertLess(rep["mp_t1_mae_mean"], 0.015, rep)
                self.assertLess(rep["mp_t2_node_mae_mean"], 0.015, rep)
                self.assertLess(rep["mp_t2_kid_mae_mean"], 0.015, rep)
                # 1-pt drift < 0.008 (including t2_v_kid)
                self.assertLess(rep["one_pt"]["t1_v_node_mae"], 0.008, rep["one_pt"])
                self.assertLess(rep["one_pt"]["t1_v_pos_mae"], 0.008, rep["one_pt"])
                self.assertLess(rep["one_pt"]["t2_v_node_mae"], 0.008, rep["one_pt"])
                self.assertLess(rep["one_pt"]["t2_v_kid_mae"], 0.008, rep["one_pt"])
                # Policy KL < 0.005
                self.assertLess(rep["one_pt"]["t2_policy_kl"], 0.005, rep["one_pt"])
                # ONNX CPU prob parity <= 1e-5 (unbounded logit/energy scale-aware check already ran inside --verify)
                self.assertLessEqual(rep["onnx_prob_max_diff"], 1e-5, rep["onnx_diffs"])
                # BN running stats strictly frozen
                self.assertEqual(rep["max_bn_drift"], 0.0)
                # ehead weights remained strictly frozen (bit-for-bit equal to src)
                sd_t2_src = torch.load(os.path.join(src, "t2.pt"), map_location="cpu", weights_only=False)
                sd_t2_dst_chk = torch.load(os.path.join(dst, "t2.pt"), map_location="cpu", weights_only=False)
                for k in sd_t2_src:
                    if k.startswith("ehead."):
                        self.assertTrue(torch.equal(sd_t2_src[k], sd_t2_dst_chk[k]), f"ehead param drifted: {k}")
                # bootstrap_match_equity is false/absent in BOTH lattice.json and meta.json
                self.assertFalse(rep["bootstrap_match_equity"])
                self.assertFalse(lat_dst.get("bootstrap_match_equity", False))
                self.assertFalse(meta_dst.get("bootstrap_match_equity", False))
                self.assertEqual(lat_dst["n_scalars"], 22)
                self.assertEqual(meta_dst["n_scalars"], 22)
                self.assertTrue(lat_dst["lview_v2"])
                self.assertEqual(lat_dst["lv_slots"], L.LV_SLOTS)
                # opt.pt MUST NOT be copied
                self.assertFalse(os.path.exists(os.path.join(dst, "opt.pt")))
                # --src was never mutated (still has bootstrap_match_equity=True and zero MP weights)
                with open(os.path.join(src, "lattice.json")) as f:
                    self.assertTrue(json.load(f)["bootstrap_match_equity"])
                # spawn_locked (sc[16]) weights remain exact 0.0 (zero Phase B distortion)
                sd_net_dst = torch.load(os.path.join(dst, "net.pt"), map_location="cpu", weights_only=False)
                sd_t2_dst = torch.load(os.path.join(dst, "t2.pt"), map_location="cpu", weights_only=False)
                self.assertEqual(float(sd_net_dst["stem.0.weight"][:, 27].abs().max().item()), 0.0)
                self.assertEqual(float(sd_t2_dst["inp.0.weight"][:, t2_ins].abs().max().item()), 0.0)
                # While pts_left MP scalar channels (sc[17..22]) are now genuinely non-zero!
                self.assertGreater(float(sd_net_dst["stem.0.weight"][:, 28:33].abs().max().item()), 0.0)
                self.assertGreater(float(sd_t2_dst["inp.0.weight"][:, t2_ins + 1 : t2_ins + 6].abs().max().item()), 0.0)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved


if __name__ == "__main__":
    unittest.main()
