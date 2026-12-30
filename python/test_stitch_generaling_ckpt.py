#!/usr/bin/env python3
"""CPU-only unit tests for two-track checkpoint cross-stitching (`stitch_generaling_ckpt.py`)."""
import json
import os
import sys
import tempfile
import unittest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L
import minions_generaling_nets as GN
import stitch_generaling_ckpt as S


def _make_dummy_ckpt(d, seed, trt_tag):
    os.makedirs(d, exist_ok=True)
    torch.manual_seed(seed)
    t0 = L.RosterT0Net(d_unit=20)
    net1 = L.PosNetArb(
        ch=128, blocks=2, d_unit=20, n_global_scalars=50, per_side_necro=True,
        dur_feat_dim=21, t1_split_world=True,
    )
    t2 = L.T2NetArb(
        c_trunk=128, ch=48, blocks=2, lview=True, energy_arch="conv3x3_pool",
        kid_move_gather=True, d_unit=20, n_global_scalars=50, per_side_necro=True,
        lv_slots=104, dur_feat_dim=21, flags_dim=8,
    )
    gen = GN.GeneralingBundle(ch_t2=48, trunk_ch=128)

    for fn in (
        "t0.onnx", "tier1_board.onnx", "tier1_world_head.onnx",
        "tier2.onnx", "tier2_energy.onnx", "gen_core.onnx", "board_ebm.onnx",
    ):
        with open(os.path.join(d, fn), "wb") as f:
            f.write(f"{trt_tag}:{fn}".encode())

    os.makedirs(os.path.join(d, "tier2_st_b32.trt_cache"), exist_ok=True)
    with open(os.path.join(d, "tier2_st_b32.trt_cache", "tag.txt"), "w") as f:
        f.write(trt_tag)
    os.makedirs(os.path.join(d, "gen_core_v2_st_g16_m256.trt_cache"), exist_ok=True)
    with open(os.path.join(d, "gen_core_v2_st_g16_m256.trt_cache", "tag.txt"), "w") as f:
        f.write(trt_tag)

    named_sets = [
        ("main", [(f"t2.{n}", p) for n, p in t2.named_parameters()] + [(f"gen.{n}", p) for n, p in gen.named_parameters()], 6e-5),
        ("trunk", [(f"t0.{n}", p) for n, p in t0.named_parameters()] + [(f"net1.{n}", p) for n, p in net1.named_parameters()], 6e-5 * 0.45),
    ]
    groups, gnames, gshapes, _ = L._build_opt_groups(named_sets, 1e-4, True)
    opt = torch.optim.AdamW(groups, lr=6e-5, weight_decay=1e-4)
    # Run 1 dummy step so every param has populated exp_avg / exp_avg_sq with unique seed-specific values
    for pg in opt.param_groups:
        for p in pg["params"]:
            p.grad = torch.full_like(p, float(seed) * 0.01)
    opt.step()
    torch.save(t0.state_dict(), os.path.join(d, "t0.pt"))
    torch.save(net1.state_dict(), os.path.join(d, "net.pt"))
    torch.save(t2.state_dict(), os.path.join(d, "t2.pt"))
    torch.save(gen.state_dict(), os.path.join(d, "gen.pt"))
    bn_crc = L._bn_stats_crc(net1, t2, t0, gen)
    compat = L._opt_compat_dict(gnames, gshapes, 6e-5, 1e-4, True, True, (1.0, 1.0, 1.0), False, False, bn_crc)
    torch.save({"compat": compat, "state_dict": opt.state_dict()}, os.path.join(d, "opt.pt"))

    lat = {
        "t1_split_global": True, "generaling_enabled": True, "arb_roster": True,
        "spells_enabled": True, "c_trunk": 128, "c_hs": 48, "d_unit": 20,
        "lv_slots": 104, "n_global_scalars": 50, "film_dim": 96, "ctx_dim": 128,
        "b_max": 5, "dur_feat_dim": 21, "flags_dim": 8,
    }
    with open(os.path.join(d, "lattice.json"), "w") as f:
        json.dump(lat, f)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"seed": seed, "bn_stats_crc": int(bn_crc)}, f)
    return t0, net1, t2, gen, bn_crc


class TestStitchGeneralingCkpt(unittest.TestCase):
    def test_stitch_weights_onnx_trt_and_warm_opt_reload(self):
        with tempfile.TemporaryDirectory() as td:
            bdir = os.path.join(td, "g232")
            gdir = os.path.join(td, "g240")
            odir = os.path.join(td, "g240_stitch")
            t0_b, tr_b, t2_b, _gen_b, crc_b = _make_dummy_ckpt(bdir, seed=11, trt_tag="BOARD")
            _t0_g, _tr_g, _t2_g, gen_g, _crc_g = _make_dummy_ckpt(gdir, seed=29, trt_tag="GEN")

            info = S.stitch_checkpoint(bdir, gdir, odir, copy_trt_caches=True)
            self.assertTrue(info["opt_stitched"])
            self.assertEqual(info["board_trt_caches"], 1)
            self.assertEqual(info["gen_trt_caches"], 1)

            # 1. Exact ONNX & TRT cache track routing
            with open(os.path.join(odir, "tier2.onnx"), "rb") as f:
                self.assertEqual(f.read(), b"BOARD:tier2.onnx")
            with open(os.path.join(odir, "gen_core.onnx"), "rb") as f:
                self.assertEqual(f.read(), b"GEN:gen_core.onnx")
            with open(os.path.join(odir, "board_ebm.onnx"), "rb") as f:
                self.assertEqual(f.read(), b"GEN:board_ebm.onnx")
            with open(os.path.join(odir, "tier2_st_b32.trt_cache", "tag.txt")) as f:
                self.assertEqual(f.read(), "BOARD")
            with open(os.path.join(odir, "gen_core_v2_st_g16_m256.trt_cache", "tag.txt")) as f:
                self.assertEqual(f.read(), "GEN")

            # 2. Exact weight routing + bn_stats_crc preservation
            t0_s = L.RosterT0Net(d_unit=20)
            net1_s = L.PosNetArb(
                ch=128, blocks=2, d_unit=20, n_global_scalars=50, per_side_necro=True,
                dur_feat_dim=21, t1_split_world=True,
            )
            t2_s = L.T2NetArb(
                c_trunk=128, ch=48, blocks=2, lview=True, energy_arch="conv3x3_pool",
                kid_move_gather=True, d_unit=20, n_global_scalars=50, per_side_necro=True,
                lv_slots=104, dur_feat_dim=21, flags_dim=8,
            )
            gen_s = GN.GeneralingBundle(ch_t2=48, trunk_ch=128)
            t0_s.load_state_dict(torch.load(os.path.join(odir, "t0.pt"), map_location="cpu", weights_only=False))
            net1_s.load_state_dict(torch.load(os.path.join(odir, "net.pt"), map_location="cpu", weights_only=False))
            t2_s.load_state_dict(torch.load(os.path.join(odir, "t2.pt"), map_location="cpu", weights_only=False))
            gen_s.load_state_dict(torch.load(os.path.join(odir, "gen.pt"), map_location="cpu", weights_only=False))

            for k, v in t2_b.state_dict().items():
                self.assertTrue(torch.equal(v, t2_s.state_dict()[k]))
            for k, v in gen_g.state_dict().items():
                self.assertTrue(torch.equal(v, gen_s.state_dict()[k]))

            crc_s = L._bn_stats_crc(net1_s, t2_s, t0_s, gen_s)
            self.assertEqual(crc_s, crc_b)

            # 3. Warm AdamW reload via `_try_load_opt_init` succeeds AND moments match per-track source
            named_sets = [
                ("main", [(f"t2.{n}", p) for n, p in t2_s.named_parameters()] + [(f"gen.{n}", p) for n, p in gen_s.named_parameters()], 6e-5),
                ("trunk", [(f"t0.{n}", p) for n, p in t0_s.named_parameters()] + [(f"net1.{n}", p) for n, p in net1_s.named_parameters()], 6e-5 * 0.45),
            ]
            groups, gnames, gshapes, _ = L._build_opt_groups(named_sets, 1e-4, True)
            opt_s = torch.optim.AdamW(groups, lr=6e-5, weight_decay=1e-4)
            compat_s = L._opt_compat_dict(gnames, gshapes, 6e-5, 1e-4, True, True, (1.0, 1.0, 1.0), False, False, crc_s)
            ok, msg = L._try_load_opt_init(opt_s, os.path.join(odir, "opt.pt"), compat_s, torch.device("cpu"))
            self.assertTrue(ok, msg)

            # Check board param exp_avg came from seed=11 (~0.011), gen param exp_avg came from seed=29 (~0.029)
            p_t2 = next(t2_s.parameters())
            p_gen = next(gen_s.parameters())
            self.assertAlmostEqual(float(opt_s.state[p_t2]["exp_avg"].mean()), 0.1 * 11 * 0.01, places=5)
            self.assertAlmostEqual(float(opt_s.state[p_gen]["exp_avg"].mean()), 0.1 * 29 * 0.01, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
