"""CPU-only unit tests for Multi-Point Play Wave 2 (16/22 scalars, mixed chunks, and add_mp_scalars surgery)."""

import json
import os
import struct
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_steps_learner as SL  # noqa: E402
import minions_lattice_learner as L  # noqa: E402
import add_mp_scalars as AMP  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
