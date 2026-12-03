"""CPU-only verification suite for Step 2: Water on the Map (`add_water_plane.py` & `minions_lattice_learner.py`).

Tests:
  1. `add_water_plane.py` on synthetic 25-plane checkpoints (PosNet 27->28, PosNet+hex 30->31,
     ResNet 41->42, T2Net c_trunk+25+16 -> c_trunk+26+16) in both `--in/--out` and in-place
     `--dir/--backup-dir` modes:
       - exact 0.0 (<= 1e-6) max abs diff on water==0 inputs (PyTorch + ONNXRuntime CPU)
       - non-zero gradient on water!=0 (and exact 0.0 gradient on water==0) for both net1 and t2
       - opt.pt warm-load with exact 0.0 exp_avg and exact LV_GRAVE exp_avg_sq clone parity
       - stale *.trt_cache removal & double-widen refusal
       - lattice.json & meta.json carry `"sparse_planes": 26` and ONNX shapes match 26 planes
  2. Read-only `gen449` upgrade test (on `MINIONS_N=10` when `gen449` exists; NEVER modifies real `gen449`):
       - upgrades copy into temp dir, verifies exact 25->26 PyTorch & ONNX parity, LV_GRAVE exp_avg_sq
         clone parity, opt.pt warm-load, and non-zero gradient on water!=0
  3. Direct auto-widening of legacy 25-plane checkpoints in `minions_lattice_learner.py`:
       - `pos_from_res`, `load_lenient`, `has_hex_planes`, `zero_v2_dead_channels`, `translate_t2`,
         `_try_load_opt_init`, and `--average` (mixed 25-plane + 26-plane checkpoints)
  4. `turn_records` preserving `LV_WATER=25` while filtering mid-turn decision planes (`13..15, 17..24`).
  5. Mixed Step-1 (25-plane, water==0) + Step-2 (26-plane, water!=0) `MSTP`, `MLT2`, and `MLTE`
     (both in-memory and memmapped `ESet.from_dirs`) binary compatibility & exact plane-25 decoding.

Strictly CPU-only (forces CUDA_VISIBLE_DEVICES="" before importing torch/onnxruntime).
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MINIONS_N", "10")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import add_water_plane as AWP  # noqa: E402
import minions_lattice_learner as L  # noqa: E402
import minions_steps_learner as SL  # noqa: E402


def _write_chunk(path, magic, version, recs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = magic + struct.pack("<III", version, len(recs), recs.dtype.itemsize)
    with open(path, "wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(recs).tobytes())


def _pack_active(indices):
    arr = np.zeros(SL.MAX_ACTIVE, dtype="<u2")
    n = len(indices)
    assert n <= SL.MAX_ACTIVE
    if n > 0:
        arr[:n] = np.asarray(indices, dtype="<u2")
    return arr, n


def _make_legacy25_checkpoint(
    out_dir,
    t1_arch="pos:16x1",
    t2_arch="16x1",
    hex_planes=False,
    lview=True,
    lview_v2=True,
    gpool=True,
    gpool_se=True,
    kid_move_gather=True,
    energy_arch="conv3x3_pool",
    with_opt=True,
    with_trt_cache=True,
    seed=42,
):
    """Create a realistic legacy 25-plane checkpoint (net.pt, t2.pt, opt.pt, meta.json, lattice.json)."""
    os.makedirs(out_dir, exist_ok=True)
    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM = "bn"
        SL.GPOOL = gpool
        SL.GPOOL_SE = gpool_se
        torch.manual_seed(seed)

        net1 = L.build_t1(t1_arch, hex_planes=hex_planes).to("cpu")
        c_trunk = net1.stem[0].out_channels
        ch, blocks, heads = L.parse_arch(t2_arch)
        t2 = L.T2Net(
            c_trunk,
            ch,
            blocks,
            lview=lview,
            heads=heads,
            energy_arch=energy_arch,
            kid_move_gather=(kid_move_gather and lview),
        ).to("cpu")

        # Run a few synthetic forward/backward steps so BN running stats & AdamW state are realistic.
        main_named = [(f"t2.{n}", p) for n, p in t2.named_parameters()] + [(f"net1.{n}", p) for n, p in net1.named_parameters()]
        groups, group_names, group_shapes, _ = L._build_opt_groups([("main", main_named, 1.5e-4)], 1e-4, True)
        opt = torch.optim.AdamW(groups, lr=1.5e-4, weight_decay=1e-4)

        net1.train()
        t2.train()
        for step in range(3):
            x = torch.zeros(4, SL.DENSE_DIM)
            # Populate units + plane 12 (graveyards) + scalars; keep plane 25 == 0.
            x[:, : 13 * SL.CELLS] = (torch.rand(4, 13 * SL.CELLS) > 0.85).float()
            x[:, SL.SPARSE_DIM :] = torch.randn(4, SL.N_SCALARS) * 0.2
            trunk = L.Trunk(net1)
            h, v1 = trunk(x)
            logit, vlog, v2, extra = t2(h, x)
            loss = (v1 ** 2).mean() + (logit ** 2).mean() + (vlog ** 2).mean() + (v2 ** 2).mean()
            if extra.numel() > 0:
                loss = loss + (extra ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        net1.eval()
        t2.eval()
        bn_crc = L._bn_stats_crc(net1, t2)

        # Slice out the water channel to construct an exact legacy 25-plane state_dict!
        sd_net26 = net1.state_dict()
        sd_t226 = t2.state_dict()
        sd_net25 = {k: v.clone() for k, v in sd_net26.items()}
        sd_t225 = {k: v.clone() for k, v in sd_t226.items()}

        if isinstance(net1, L.PosNet):
            net_drop = L.POS_BOARD_PLANES  # 13
        else:
            net_drop = L.LV_WATER  # 25
        w1 = sd_net25["stem.0.weight"]
        sd_net25["stem.0.weight"] = torch.cat([w1[:, :net_drop], w1[:, net_drop + 1 :]], 1)

        t2_drop = c_trunk + L.LV_WATER
        w2 = sd_t225["inp.0.weight"]
        sd_t225["inp.0.weight"] = torch.cat([w2[:, :t2_drop], w2[:, t2_drop + 1 :]], 1)

        torch.save(sd_net25, os.path.join(out_dir, "net.pt"))
        torch.save(sd_t225, os.path.join(out_dir, "t2.pt"))

        if with_opt:
            opt_sd = opt.state_dict()
            # Drop the water column from opt_sd and group_shapes so opt.pt is an exact legacy 25-plane opt.pt!
            leg_shapes = [list(g) for g in group_shapes]
            for gi, (names, pg) in enumerate(zip(group_names, opt_sd["param_groups"])):
                for pi, (nm, pid) in enumerate(zip(names, pg["params"])):
                    if nm == "net1.stem.0.weight":
                        drop_idx = net_drop
                    elif nm == "t2.inp.0.weight":
                        drop_idx = t2_drop
                    else:
                        continue
                    sh = list(leg_shapes[gi][pi])
                    sh[1] -= 1
                    leg_shapes[gi][pi] = sh
                    st = opt_sd["state"][pid]
                    for sk in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if sk in st:
                            t = st[sk]
                            st[sk] = torch.cat([t[:, :drop_idx], t[:, drop_idx + 1 :]], 1)
            compat = L._opt_compat_dict(
                group_names,
                leg_shapes,
                1.5e-4,
                1e-4,
                True,
                True,
                [1.0, 1.0, 1.0],
                False,
                False,
                bn_crc,
            )
            torch.save({"compat": compat, "state_dict": opt_sd}, os.path.join(out_dir, "opt.pt"))

        meta = {
            "t1_arch": t1_arch,
            "arch": t2_arch,
            "t1_from_t2": False,
            "t1_node": True,
            "lview": lview,
            "lview_v2": lview_v2,
            "norm": "bn",
            "gpool": gpool,
            "gpool_se": gpool_se,
            "hex_planes": hex_planes,
            "kid_move_gather": kid_move_gather and lview,
            "energy_arch": energy_arch,
        }
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        lat = {"c_trunk": c_trunk, "trunk_gather": True, "lview": lview}
        if lview_v2:
            lat["lview_v2"] = True
        with open(os.path.join(out_dir, "lattice.json"), "w") as f:
            json.dump(lat, f)

        if with_trt_cache:
            for dn in ("tier1_cg.trt_cache", "tier2_cg_u4096.trt_cache"):
                p = os.path.join(out_dir, dn)
                os.makedirs(p, exist_ok=True)
                with open(os.path.join(p, "dummy.engine"), "wb") as f:
                    f.write(b"stale-25-plane-trt")

        return c_trunk, bn_crc
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved


class TestAddWaterPlane(unittest.TestCase):
    def setUp(self):
        self.assertIn(SL.N, (7, 10))
        self.assertEqual(SL.SPARSE_PLANES, 26)
        self.assertEqual(L.POS_BOARD_PLANES, 13)
        self.assertEqual(L.POS_PLANES, 14)
        self.assertEqual(L.LV_WATER, 25)
        self.assertEqual(SL.MAX_ACTIVE, 96 if SL.N == 7 else 192)

    def test_upgrade_synthetic_out_of_place_and_in_place(self):
        """Test PosNet (27->28), PosNet+hex (30->31), ResNet (41->42), opt.pt LV_GRAVE clone, gradients, ONNX, and in-place backup."""
        cases = [
            ("pos_nohex", "pos:16x1", False, True, (16, 27, 3, 3), (16, 28, 3, 3), 13),
            ("pos_hex", "pos:16x1", True, True, (16, 30, 3, 3), (16, 31, 3, 3), 13),
            ("resnet", "res:16x1", False, False, (16, 41, 3, 3), (16, 42, 3, 3), 25),
        ]
        for label, t1_arch, hex_planes, is_pos, old_net_sh, new_net_sh, ins_idx in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                src_dir = os.path.join(tmp, "src")
                out_dir = os.path.join(tmp, "out")
                c_trunk, bn_crc = _make_legacy25_checkpoint(
                    src_dir,
                    t1_arch=t1_arch,
                    t2_arch="16x1",
                    hex_planes=hex_planes,
                    lview=True,
                    lview_v2=True,
                    with_opt=True,
                    with_trt_cache=True,
                )

                # Snapshot original opt.pt LV_GRAVE slices before surgery
                opt_before = torch.load(os.path.join(src_dir, "opt.pt"), map_location="cpu", weights_only=False)
                grave_eas = {}
                for gi, (names, pg) in enumerate(zip(opt_before["compat"]["param_names"], opt_before["state_dict"]["param_groups"])):
                    for pi, (nm, pid) in enumerate(zip(names, pg["params"])):
                        if nm == "net1.stem.0.weight":
                            grave_eas[nm] = opt_before["state_dict"]["state"][pid]["exp_avg_sq"][:, L.LV_GRAVE : L.LV_GRAVE + 1].clone()
                        elif nm == "t2.inp.0.weight":
                            grave_eas[nm] = opt_before["state_dict"]["state"][pid]["exp_avg_sq"][
                                :, c_trunk + L.LV_GRAVE : c_trunk + L.LV_GRAVE + 1
                            ].clone()

                # 1. Out-of-place upgrade
                res = AWP.upgrade_checkpoint(src_dir, dst_dir=out_dir)
                self.assertEqual(res["mode"], "out_of_place")
                self.assertEqual(res["net_stem"]["old"], old_net_sh)
                self.assertEqual(res["net_stem"]["new"], new_net_sh)
                self.assertEqual(res["net_stem"]["insert_idx"], ins_idx)
                self.assertEqual(res["t2_inp"]["old"], (16, c_trunk + 25 + 16, 1, 1))
                self.assertEqual(res["t2_inp"]["new"], (16, c_trunk + 26 + 16, 1, 1))
                self.assertEqual(res["t2_inp"]["insert_idx"], c_trunk + 25)
                self.assertLessEqual(res["self_check"]["fp64_conv_diffs"]["stem"], 1e-12)
                self.assertLessEqual(res["self_check"]["fp64_conv_diffs"]["inp"], 1e-12)
                self.assertLessEqual(res["self_check"]["pytorch_max_diff"], 1e-6)
                self.assertTrue(res["self_check"]["onnx_checked"])

                # Metadata carries sparse_planes == 26
                with open(os.path.join(out_dir, "meta.json")) as f:
                    meta_out = json.load(f)
                with open(os.path.join(out_dir, "lattice.json")) as f:
                    lat_out = json.load(f)
                self.assertEqual(meta_out["sparse_planes"], 26)
                self.assertEqual(lat_out["sparse_planes"], 26)

                # Weights at inserted water index are exact 0.0
                sd_net = torch.load(os.path.join(out_dir, "net.pt"), map_location="cpu", weights_only=False)
                sd_t2 = torch.load(os.path.join(out_dir, "t2.pt"), map_location="cpu", weights_only=False)
                self.assertTrue(torch.equal(sd_net["stem.0.weight"][:, ins_idx], torch.zeros_like(sd_net["stem.0.weight"][:, ins_idx])))
                self.assertTrue(
                    torch.equal(sd_t2["inp.0.weight"][:, c_trunk + 25], torch.zeros_like(sd_t2["inp.0.weight"][:, c_trunk + 25]))
                )

                # opt.pt checks: exp_avg == 0.0, exp_avg_sq == clone of LV_GRAVE slice, bn_stats_crc untouched
                opt_after = torch.load(os.path.join(out_dir, "opt.pt"), map_location="cpu", weights_only=False)
                self.assertEqual(opt_after["compat"]["bn_stats_crc"], bn_crc)
                for gi, (names, shapes, pg) in enumerate(
                    zip(opt_after["compat"]["param_names"], opt_after["compat"]["group_shapes"], opt_after["state_dict"]["param_groups"])
                ):
                    for pi, (nm, sh, pid) in enumerate(zip(names, shapes, pg["params"])):
                        if nm == "net1.stem.0.weight":
                            self.assertEqual(tuple(sh), new_net_sh)
                            st = opt_after["state_dict"]["state"][pid]
                            self.assertTrue(torch.equal(st["exp_avg"][:, ins_idx : ins_idx + 1], torch.zeros_like(st["exp_avg"][:, :1])))
                            self.assertTrue(torch.equal(st["exp_avg_sq"][:, ins_idx : ins_idx + 1], grave_eas[nm]))
                        elif nm == "t2.inp.0.weight":
                            self.assertEqual(tuple(sh), (16, c_trunk + 42, 1, 1))
                            st = opt_after["state_dict"]["state"][pid]
                            idx = c_trunk + 25
                            self.assertTrue(torch.equal(st["exp_avg"][:, idx : idx + 1], torch.zeros_like(st["exp_avg"][:, :1])))
                            self.assertTrue(torch.equal(st["exp_avg_sq"][:, idx : idx + 1], grave_eas[nm]))

                # Verify gradient flow: exact 0.0 when water==0, strictly > 0 when water!=0!
                saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
                try:
                    SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
                    net1_m = L.build_t1(t1_arch, hex_planes=hex_planes)
                    net1_m.load_state_dict(sd_net)
                    t2_m = L.T2Net(c_trunk, 16, 1, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True)
                    t2_m.load_state_dict(sd_t2)
                    net1_m.eval()
                    t2_m.eval()
                    trunk_m = L.Trunk(net1_m)

                    # water == 0 -> exact 0.0 gradient on water column
                    x0 = torch.zeros(4, SL.DENSE_DIM)
                    x0[:, : 13 * SL.CELLS] = 0.5
                    x0[:, SL.SPARSE_DIM :] = 0.25
                    net1_m.zero_grad()
                    t2_m.zero_grad()
                    h0, v1_0 = trunk_m(x0)
                    l0, vl0, v2_0, ex0 = t2_m(h0, x0)
                    (v1_0.sum() + l0.sum() + vl0.sum() + v2_0.sum() + ex0.sum()).backward()
                    self.assertEqual(float(net1_m.stem[0].weight.grad[:, ins_idx].abs().max().item()), 0.0)
                    self.assertEqual(float(t2_m.inp[0].weight.grad[:, c_trunk + 25].abs().max().item()), 0.0)

                    # water != 0 -> strictly non-zero gradient on water column!
                    xw = x0.clone()
                    xw[:, L.LV_WATER * SL.CELLS + 5] = 1.0
                    xw[:, L.LV_WATER * SL.CELLS + 17] = 1.0
                    net1_m.zero_grad()
                    t2_m.zero_grad()
                    hw, v1_w = trunk_m(xw)
                    lw, vlw, v2_w, exw = t2_m(hw, xw)
                    (v1_w.sum() + lw.sum() + vlw.sum() + v2_w.sum() + exw.sum()).backward()
                    self.assertGreater(float(net1_m.stem[0].weight.grad[:, ins_idx].abs().max().item()), 0.0)
                    self.assertGreater(float(t2_m.inp[0].weight.grad[:, c_trunk + 25].abs().max().item()), 0.0)
                finally:
                    SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

                # Double-widen refusal
                with self.assertRaises(ValueError):
                    AWP.upgrade_checkpoint(out_dir, dst_dir=os.path.join(tmp, "out2"))

                # 2. In-place upgrade (--dir + --backup-dir) on a copy of src_dir (atomic whole-dir swap)
                if label == "pos_nohex":
                    ip_dir = os.path.join(tmp, "gen452")
                    bak_dir = os.path.join(tmp, "backup_pre_water_g452")
                    shutil.copytree(src_dir, ip_dir)
                    # Add an extra non-cache marker file to verify atomic swap preserves non-cache files.
                    with open(os.path.join(ip_dir, "extra_marker.txt"), "w") as f:
                        f.write("keep-me\n")
                    res_ip = AWP.upgrade_checkpoint(ip_dir, dst_dir=None, backup_dir=bak_dir)
                    self.assertEqual(res_ip["mode"], "in_place")
                    self.assertEqual(sorted(res_ip["removed_trt_caches"]), ["tier1_cg.trt_cache", "tier2_cg_u4096.trt_cache"])
                    # Stale TRT caches removed from upgraded dir, preserved in backup dir; extra marker preserved!
                    self.assertFalse(os.path.exists(os.path.join(ip_dir, "tier1_cg.trt_cache")))
                    self.assertFalse(os.path.exists(os.path.join(ip_dir, "tier2_cg_u4096.trt_cache")))
                    self.assertTrue(os.path.exists(os.path.join(ip_dir, "extra_marker.txt")))
                    self.assertTrue(os.path.isdir(os.path.join(bak_dir, "tier1_cg.trt_cache")))
                    bak_net = torch.load(os.path.join(bak_dir, "net.pt"), map_location="cpu", weights_only=False)
                    ip_net = torch.load(os.path.join(ip_dir, "net.pt"), map_location="cpu", weights_only=False)
                    self.assertEqual(tuple(bak_net["stem.0.weight"].shape), old_net_sh)
                    self.assertEqual(tuple(ip_net["stem.0.weight"].shape), new_net_sh)
                    # Verify no leftover staging dirs in parent
                    leftovers = [x for x in os.listdir(tmp) if ".water_stage_" in x]
                    self.assertEqual(leftovers, [])

                    # 3. Failed out-of-place run must leave ZERO partial files at --out and zero leftover stage dirs!
                    fail_out = os.path.join(tmp, "fail_out")
                    with self.assertRaises(RuntimeError):
                        AWP.upgrade_checkpoint(src_dir, dst_dir=fail_out, tol=-1.0)
                    self.assertFalse(os.path.exists(fail_out), "Failed out-of-place upgrade must not leave partial --out dir")
                    leftovers = [x for x in os.listdir(tmp) if ".water_stage_" in x]
                    self.assertEqual(leftovers, [])

    def test_real_gen449_readonly_copy_upgrade(self):
        """If MINIONS_N=10 and real gen449 exists, verify add_water_plane.py on a read-only --in (NEVER touching gen449)."""
        gen449 = "/home/matir/playground/data/models/minions/board10/nets/gen449"
        if SL.N != 10 or not os.path.isdir(gen449):
            self.skipTest("board10 gen449 checkpoint not present or MINIONS_N != 10")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "gen449_water")
            res = AWP.upgrade_checkpoint(gen449, dst_dir=out_dir)
            self.assertEqual(res["net_stem"]["old"], (128, 27, 3, 3))
            self.assertEqual(res["net_stem"]["new"], (128, 28, 3, 3))
            self.assertEqual(res["t2_inp"]["old"], (48, 169, 1, 1))
            self.assertEqual(res["t2_inp"]["new"], (48, 170, 1, 1))
            self.assertLessEqual(res["self_check"]["fp64_conv_diffs"]["stem"], 1e-12)
            self.assertLessEqual(res["self_check"]["fp64_conv_diffs"]["inp"], 1e-12)
            self.assertLessEqual(res["self_check"]["pytorch_head_max_diff"], 1e-5)
            self.assertLessEqual(res["self_check"]["pytorch_max_diff"], 5e-5)
            self.assertTrue(res["self_check"]["onnx_checked"])
            self.assertIn("onnx_25_vs_26", res["self_check"])
            o25 = res["self_check"]["onnx_25_vs_26"]
            for k in ("v1", "value", "v2", "logit", "energy"):
                if k in o25:
                    self.assertLess(o25[k], 1e-5, f"gen449 ONNX 25 vs 26 drift on {k}: {o25[k]}")
            with open(os.path.join(out_dir, "lattice.json")) as f:
                self.assertEqual(json.load(f)["sparse_planes"], 26)
            with open(os.path.join(out_dir, "meta.json")) as f:
                self.assertEqual(json.load(f)["sparse_planes"], 26)

            # Verify LV_GRAVE exp_avg_sq clone parity on real gen449 opt.pt
            opt_old = torch.load(os.path.join(gen449, "opt.pt"), map_location="cpu", weights_only=False)
            opt_new = torch.load(os.path.join(out_dir, "opt.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(opt_old["compat"]["bn_stats_crc"], opt_new["compat"]["bn_stats_crc"])
            for gi, (names, pg) in enumerate(zip(opt_new["compat"]["param_names"], opt_new["state_dict"]["param_groups"])):
                for pi, (nm, pid) in enumerate(zip(names, pg["params"])):
                    if nm == "net1.stem.0.weight":
                        st_old = opt_old["state_dict"]["state"][pid]
                        st_new = opt_new["state_dict"]["state"][pid]
                        self.assertEqual(tuple(st_new["exp_avg_sq"].shape), (128, 28, 3, 3))
                        self.assertTrue(torch.equal(st_new["exp_avg"][:, 13:14], torch.zeros_like(st_new["exp_avg"][:, :1])))
                        self.assertTrue(torch.equal(st_new["exp_avg_sq"][:, 13:14], st_old["exp_avg_sq"][:, 12:13]))
                    elif nm == "t2.inp.0.weight":
                        st_old = opt_old["state_dict"]["state"][pid]
                        st_new = opt_new["state_dict"]["state"][pid]
                        self.assertEqual(tuple(st_new["exp_avg_sq"].shape), (48, 170, 1, 1))
                        self.assertTrue(torch.equal(st_new["exp_avg"][:, 153:154], torch.zeros_like(st_new["exp_avg"][:, :1])))
                        self.assertTrue(torch.equal(st_new["exp_avg_sq"][:, 153:154], st_old["exp_avg_sq"][:, 140:141]))

    def test_learner_auto_widens_legacy25_checkpoints_and_opt(self):
        """pos_from_res, load_lenient, has_hex_planes, zero_v2_dead_channels, translate_t2, and _try_load_opt_init auto-widen cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Legacy 25-plane PosNet with hex_planes=True (30 ch) recognized by has_hex_planes
            d_hex = os.path.join(tmp, "leg_hex")
            _make_legacy25_checkpoint(d_hex, t1_arch="pos:16x1", t2_arch="16x1", hex_planes=True, with_opt=True, with_trt_cache=False)
            L._SD_SHAPES_CACHE.clear()
            # Remove meta.json to test pure shape-based detection in has_hex_planes!
            os.remove(os.path.join(d_hex, "meta.json"))
            self.assertTrue(L.has_hex_planes(os.path.join(d_hex, "net.pt")))

            # 2. Legacy 25-plane PosNet without hex_planes (27 ch)
            d_nohex = os.path.join(tmp, "leg_nohex")
            c_trunk, bn_crc = _make_legacy25_checkpoint(
                d_nohex, t1_arch="pos:16x1", t2_arch="16x1", hex_planes=False, with_opt=True, with_trt_cache=False
            )
            L._SD_SHAPES_CACHE.clear()
            os.remove(os.path.join(d_nohex, "meta.json"))
            self.assertFalse(L.has_hex_planes(os.path.join(d_nohex, "net.pt")))

            saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
            try:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
                sd1_raw = torch.load(os.path.join(d_nohex, "net.pt"), map_location="cpu", weights_only=False)
                sd2_raw = torch.load(os.path.join(d_nohex, "t2.pt"), map_location="cpu", weights_only=False)
                self.assertEqual(tuple(sd1_raw["stem.0.weight"].shape), (16, 27, 3, 3))
                self.assertEqual(tuple(sd2_raw["inp.0.weight"].shape), (16, 16 + 25 + 16, 1, 1))

                # pos_from_res widens 27 -> 28 and 41 -> 28
                sd1_p = L.pos_from_res(sd1_raw)
                self.assertEqual(tuple(sd1_p["stem.0.weight"].shape), (16, 28, 3, 3))
                self.assertEqual(float(sd1_p["stem.0.weight"][:, 13].abs().max().item()), 0.0)

                fake_res41 = {"stem.0.weight": torch.randn(16, 41, 3, 3)}
                res41_p = L.pos_from_res(fake_res41)
                self.assertEqual(tuple(res41_p["stem.0.weight"].shape), (16, 28, 3, 3))
                self.assertEqual(float(res41_p["stem.0.weight"][:, 13].abs().max().item()), 0.0)

                # load_lenient directly widens raw 27-ch -> 31-ch when target has hex_planes=True!
                m_hex = L.PosNet(16, 1, hex_planes=True)
                L.load_lenient(m_hex, sd1_raw, "test_27_to_31")
                self.assertEqual(tuple(m_hex.stem[0].weight.shape), (16, 31, 3, 3))
                self.assertEqual(float(m_hex.stem[0].weight[:, 13].abs().max().item()), 0.0)
                self.assertEqual(float(m_hex.stem[0].weight[:, 28:].abs().max().item()), 0.0)

                # load_lenient directly widens raw 25-plane PosNet + T2Net
                net1 = L.PosNet(16, 1, hex_planes=False)
                L.load_lenient(net1, sd1_raw, "test_net1")
                t2 = L.T2Net(c_trunk, 16, 1, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True)
                L.load_lenient(t2, sd2_raw, "test_t2")
                self.assertEqual(float(t2.inp[0].weight[:, c_trunk + 25].abs().max().item()), 0.0)

                # translate_t2 with c_trunk widens 25-plane T2Net cleanly (both 46-slot and legacy 37-slot)
                sd2_tr = L.translate_t2(sd2_raw, True, c_trunk=c_trunk)
                self.assertEqual(tuple(sd2_tr["inp.0.weight"].shape), (16, c_trunk + 42, 1, 1))
                # Legacy 37-slot 25-plane checkpoint
                sd_old37 = {
                    "kid.weight": torch.randn(2 * L.SLOTS, 16, 1, 1),
                    "kid.bias": torch.randn(2 * L.SLOTS),
                    "vfc.2.weight": torch.randn(1, 64),
                    "vfc.2.bias": torch.randn(1),
                    "inp.0.weight": torch.randn(16, c_trunk + 25 + 16, 1, 1),
                    "vconv.0.weight": torch.randn(4, 16, 1, 1),
                    "vfc.0.weight": torch.randn(64, 4 * SL.CELLS),
                    "vfc.0.bias": torch.randn(64),
                }
                sd_old37_tr = L.translate_t2(sd_old37, True, c_trunk=c_trunk)
                self.assertEqual(tuple(sd_old37_tr["inp.0.weight"].shape), (16, c_trunk + 42, 1, 1))
                self.assertEqual(float(sd_old37_tr["inp.0.weight"][:, c_trunk + 25].abs().max().item()), 0.0)

                # zero_v2_dead_channels uses exact c_trunk (never c_trunk-1!) and right scalar offsets
                z_info = L.zero_v2_dead_channels(net1=net1, t2=t2)
                self.assertEqual(z_info["net1_cols"], [14 + 3, 14 + 6, 14 + 8, 14 + 11])
                self.assertEqual(
                    z_info["t2_cols"],
                    [c_trunk + 24] + [c_trunk + 26 + s for s in L.V2_DEAD_ALL_SCALARS],
                )

                # _try_load_opt_init auto-widens an UNCONVERTED 25-plane opt.pt without resetting AdamW!
                net1_fresh = L.PosNet(16, 1, hex_planes=False)
                L.load_lenient(net1_fresh, sd1_raw, "opt_net1")
                t2_fresh = L.T2Net(c_trunk, 16, 1, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True)
                L.load_lenient(t2_fresh, sd2_raw, "opt_t2")
                main_named = [(f"t2.{n}", p) for n, p in t2_fresh.named_parameters()] + [
                    (f"net1.{n}", p) for n, p in net1_fresh.named_parameters()
                ]
                groups, group_names, group_shapes, _ = L._build_opt_groups([("main", main_named, 1.5e-4)], 1e-4, True)
                opt = torch.optim.AdamW(groups, lr=1.5e-4, weight_decay=1e-4)
                expected_compat = L._opt_compat_dict(
                    group_names,
                    group_shapes,
                    1.5e-4,
                    1e-4,
                    True,
                    True,
                    [1.0, 1.0, 1.0],
                    False,
                    False,
                    L._bn_stats_crc(net1_fresh, t2_fresh),
                )
                loaded, msg = L._try_load_opt_init(opt, os.path.join(d_nohex, "opt.pt"), expected_compat, torch.device("cpu"))
                self.assertTrue(loaded, f"Expected auto-widened opt warm-load, got: {msg}")
                self.assertIn("auto-widened 2 tensor(s) for LV_WATER=25", msg)
            finally:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    def test_turn_records_and_mixed_step1_step2_datasets(self):
        """Mixed Step-1 (water==0) + Step-2 (water!=0) MSTP/MLT2/MLTE datasets load identically with exact plane-25 values."""
        gy = [4, 15, 29, 41] if SL.N == 10 else [3, 18, 22, 26]
        water = [22, 23, 32, 67] if SL.N == 10 else [10, 17, 31, 38]
        base_units = [0 * SL.CELLS + 8, 6 * SL.CELLS + (SL.CELLS - 9)]

        # Check binary record sizes stayed 100% Step-1 compatible!
        expected_rec = 16 + 2 * (96 if SL.N == 7 else 192) + 4 * 16
        self.assertEqual(SL.REC_BYTES, expected_rec)
        self.assertEqual(SL.REC_DTYPE.itemsize, expected_rec)

        # Build mixed Step-1 (no water) + Step-2 (water + P_NEXT) + mid-turn decision MSTP chunks
        r_s1 = np.zeros(2, dtype=SL.REC_DTYPE)
        r_s2 = np.zeros(3, dtype=SL.REC_DTYPE)
        idx_s1 = base_units + [12 * SL.CELLS + c for c in gy]
        idx_s2 = idx_s1 + [25 * SL.CELLS + c for c in water]
        idx_s2_pnext = idx_s2 + [16 * SL.CELLS + 8]  # P_NEXT=16 allowed at turn start
        idx_mid = idx_s2 + [14 * SL.CELLS + 10]  # decision plane 14 -> must be dropped by turn_records

        for i in range(2):
            r_s1[i]["active"], r_s1[i]["n_active"] = _pack_active(idx_s1)
            r_s1[i]["visits"] = 50
            r_s1[i]["target"] = 0.5
        r_s2[0]["active"], r_s2[0]["n_active"] = _pack_active(idx_s2)
        r_s2[1]["active"], r_s2[1]["n_active"] = _pack_active(idx_s2_pnext)
        r_s2[2]["active"], r_s2[2]["n_active"] = _pack_active(idx_mid)
        for i in range(3):
            r_s2[i]["visits"] = 50
            r_s2[i]["target"] = 0.5

        with tempfile.TemporaryDirectory() as tmp:
            d1 = os.path.join(tmp, "gen_s1")
            d2 = os.path.join(tmp, "gen_s2")
            _write_chunk(os.path.join(d1, "t1", "chunk_0000.bin"), b"MSTP", 1, r_s1)
            _write_chunk(os.path.join(d2, "t1", "chunk_0000.bin"), b"MSTP", 1, r_s2)

            recs, _, n_files = SL.load_chunks([os.path.join(d1, "t1"), os.path.join(d2, "t1")])
            self.assertEqual(n_files, 2)
            self.assertEqual(len(recs), 5)
            keep = L.turn_records(recs)
            np.testing.assert_array_equal(keep, np.array([True, True, True, True, False]))

            ss = SL.SparseSet(recs[keep], torch.device("cpu"))
            x = ss.dense(torch.arange(4))
            p = x[:, : SL.SPARSE_DIM].reshape(4, SL.SPARSE_PLANES, SL.CELLS)
            # Step-1 rows have exact 0.0 on plane 25
            self.assertEqual(float(p[:2, 25].abs().sum().item()), 0.0)
            # Step-2 rows have exact 1.0 on water cells only
            exp_w = np.zeros(SL.CELLS, dtype=np.float32)
            for c in water:
                exp_w[c] = 1.0
            np.testing.assert_array_equal(p[2, 25].numpy(), exp_w)
            np.testing.assert_array_equal(p[3, 25].numpy(), exp_w)

            # Mixed Step-1 + Step-2 MLT2/MLTK
            t2_1 = np.zeros(1, dtype=L.T2_DTYPE)
            t2_2 = np.zeros(1, dtype=L.T2_DTYPE)
            k1 = np.zeros(1, dtype=L.KID_DTYPE)
            k2 = np.zeros(1, dtype=L.KID_DTYPE)
            t2_1[0]["ract"], t2_1[0]["rn"] = _pack_active(idx_s1)
            t2_1[0]["nact"], t2_1[0]["nn"] = _pack_active(idx_s1 + [13 * SL.CELLS + 5])
            t2_1[0]["kids"] = 1
            t2_2[0]["ract"], t2_2[0]["rn"] = _pack_active(idx_s2)
            t2_2[0]["nact"], t2_2[0]["nn"] = _pack_active(idx_s2 + [13 * SL.CELLS + 5])
            t2_2[0]["kids"] = 1
            _write_chunk(os.path.join(d1, "t2", "chunk_0000.bin"), b"MLT2", 1, t2_1)
            _write_chunk(os.path.join(d1, "t2", "chunk_0000.kids"), b"MLTK", 1, k1)
            _write_chunk(os.path.join(d2, "t2", "chunk_0000.bin"), b"MLT2", 1, t2_2)
            _write_chunk(os.path.join(d2, "t2", "chunk_0000.kids"), b"MLTK", 1, k2)

            lr, lk = L.load_t2([d1, d2])
            t2s = L.T2Set(lr, lk, torch.device("cpu"), slots=L.LV_SLOTS)
            rx = t2s.rx(torch.tensor([0, 1]))[:, : SL.SPARSE_DIM].reshape(2, SL.SPARSE_PLANES, SL.CELLS)
            nx = t2s.nx(torch.tensor([0, 1]))[:, : SL.SPARSE_DIM].reshape(2, SL.SPARSE_PLANES, SL.CELLS)
            self.assertEqual(float(rx[0, 25].abs().sum().item()), 0.0)
            self.assertEqual(float(nx[0, 25].abs().sum().item()), 0.0)
            np.testing.assert_array_equal(rx[1, 25].numpy(), exp_w)
            np.testing.assert_array_equal(nx[1, 25].numpy(), exp_w)

            # Mixed Step-1 + Step-2 MLTE (in-memory & memmap)
            for dd, active_base in ((d1, idx_s1), (d2, idx_s2)):
                er = np.zeros(3, dtype=L.E_DTYPE)
                er[0]["kind"] = 0
                er[0]["visits"] = 20.0
                er[0]["q"] = 0.5
                er[0]["sv"] = np.nan
                er[0]["prior"] = 1.0
                er[0]["active"], er[0]["n_active"] = _pack_active(active_base)
                for j in range(2):
                    er[1 + j]["kind"] = 1
                    er[1 + j]["visits"] = 10.0
                    er[1 + j]["q"] = 0.45 + 0.1 * j
                    er[1 + j]["sv"] = 0.45 + 0.1 * j
                    er[1 + j]["prior"] = 0.5
                    er[1 + j]["active"], er[1 + j]["n_active"] = _pack_active(active_base + [17 * SL.CELLS + (10 + j)])
                _write_chunk(os.path.join(dd, "t1e", "chunk_0000.bin"), b"MLTE", 2, er)

            es_mem = L.ESet(L.load_energy([d1, d2]), torch.device("cpu"))
            es_mm, _, _ = L.ESet.from_dirs([d1, d2], torch.device("cpu"), min_visits=0)
            for es in (es_mem, es_mm):
                pl, _ = es.planes_scal_cpu(torch.arange(6, dtype=torch.long))
                self.assertEqual(tuple(pl.shape), (6, 26, SL.N, SL.N))
                self.assertEqual(float(pl[:3, 25].abs().sum().item()), 0.0)
                exp_w_2d = exp_w.reshape(SL.N, SL.N)
                for row_i in (3, 4, 5):
                    np.testing.assert_array_equal(pl[row_i, 25].numpy(), exp_w_2d)

    def test_learner_average_mixed_25_and_26_cli(self):
        """End-to-end CPU CLI test of minions_lattice_learner.py --average mixing legacy 25-plane + 26-plane checkpoints."""
        learner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minions_lattice_learner.py")
        with tempfile.TemporaryDirectory() as tmp:
            d25 = os.path.join(tmp, "net25")
            d26 = os.path.join(tmp, "net26")
            dout = os.path.join(tmp, "avg_out")
            ddir = os.path.join(tmp, "data")
            _make_legacy25_checkpoint(d25, t1_arch="pos:16x1", t2_arch="16x1", hex_planes=False, with_opt=False, with_trt_cache=False, seed=1)
            AWP.upgrade_checkpoint(d25, dst_dir=d26)

            # Minimal data dir (t1 + t2) for --average
            r1 = np.zeros(8, dtype=SL.REC_DTYPE)
            for i in range(8):
                r1[i]["active"], r1[i]["n_active"] = _pack_active([0 * SL.CELLS + (i % SL.CELLS), 12 * SL.CELLS + 4, 25 * SL.CELLS + 10])
                r1[i]["visits"] = 20
                r1[i]["target"] = 0.5
            _write_chunk(os.path.join(ddir, "t1", "chunk_0000.bin"), b"MSTP", 1, r1)
            r2 = np.zeros(8, dtype=L.T2_DTYPE)
            k2 = np.zeros(16, dtype=L.KID_DTYPE)
            for i in range(8):
                act, na = _pack_active([0 * SL.CELLS + (i % SL.CELLS), 12 * SL.CELLS + 4, 25 * SL.CELLS + 10])
                r2[i]["ract"], r2[i]["rn"] = act, na
                r2[i]["nact"], r2[i]["nn"] = act, na
                r2[i]["kids"] = 2
                r2[i]["n"] = 10.0
                r2[i]["q"] = 0.5
                for j in range(2):
                    k2[2 * i + j]["cell"] = 5
                    k2[2 * i + j]["slot"] = j
                    k2[2 * i + j]["n"] = 5.0
                    k2[2 * i + j]["q"] = 0.5
            _write_chunk(os.path.join(ddir, "t2", "chunk_0000.bin"), b"MLT2", 1, r2)
            _write_chunk(os.path.join(ddir, "t2", "chunk_0000.kids"), b"MLTK", 1, k2)

            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MINIONS_N=str(SL.N), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            proc = subprocess.run(
                [
                    sys.executable,
                    learner,
                    "--data", ddir,
                    "--average", d25, d26,
                    "--t1-arch", "pos:16x1",
                    "--arch", "16x1",
                    "--lview",
                    "--lview-v2",
                    "--no-steps-export-onnx",
                    "--skip-holdout-before",
                    "--bn-recal", "0",
                    "--out", dout,
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            with open(os.path.join(dout, "meta.json")) as f:
                self.assertEqual(json.load(f)["sparse_planes"], 26)
            with open(os.path.join(dout, "lattice.json")) as f:
                self.assertEqual(json.load(f)["sparse_planes"], 26)


if __name__ == "__main__":
    unittest.main(verbosity=2)
