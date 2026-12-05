"""CPU-only unit tests for Standalone exile_unit (Sacrifice) — dynamic lv_slots (46/47),
translate_t2 92->94, opt.pt widening, add_exile_slot.py surgery, and chained MP+Exile composition.
Works on both MINIONS_N=7 and MINIONS_N=10."""

import filecmp
import json
import os
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_steps_learner as SL  # noqa: E402
import minions_lattice_learner as L  # noqa: E402
import add_exile_slot as AES  # noqa: E402
import add_mp_scalars as AMP  # noqa: E402
import export_hybrid_t2 as EHT  # noqa: E402
import minions_policy_distill as MPD  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN514_BACKUP_DIR = os.path.join(REPO_ROOT, "data", "models", "minions", "board10", "backup_pre_mp_exile_g514", "gen514")
GEN514_DIR = (
    GEN514_BACKUP_DIR
    if os.path.isdir(GEN514_BACKUP_DIR)
    else os.path.join(REPO_ROOT, "data", "models", "minions", "board10", "nets", "gen514")
)


def _make_synthetic_ckpt(
    out_dir,
    dev,
    n_scalars=16,
    lv_slots=46,
    hex_planes=False,
    kid_move_gather=True,
    no_decay_1d=True,
    strip_lv_slots_meta=False,
    seed=19,
):
    """Build a synthetic PosNet + T2Net checkpoint with populated AdamW opt.pt and ONNX exports."""
    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
        torch.manual_seed(seed)
        net1 = L.build_t1("pos:16x2", hex_planes=hex_planes, n_scalars=n_scalars).to(dev)
        t2 = L.T2Net(
            16,
            12,
            2,
            lview=True,
            energy_arch="conv3x3_pool",
            kid_move_gather=kid_move_gather,
            n_scalars=n_scalars,
            lv_slots=lv_slots,
        ).to(dev)
        trunk = L.Trunk(net1).to(dev)

        main_named = [(f"t2.{n}", p) for n, p in t2.named_parameters()] + [(f"net1.{n}", p) for n, p in net1.named_parameters()]
        groups, g_names, g_shapes, _ = L._build_opt_groups([("main", main_named, 1e-3)], 1e-4, no_decay_1d)
        opt = torch.optim.AdamW(groups, lr=1e-3, weight_decay=1e-4)
        for _ in range(2):
            x = torch.randn(4, SL.SPARSE_DIM + n_scalars)
            h, v1 = trunk(x)
            lg, vl, v2, ex = t2(h, x)
            loss = v1.pow(2).mean() + lg.pow(2).mean() + vl.pow(2).mean() + v2.pow(2).mean() + ex.pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net1.eval()
        t2.eval()

        os.makedirs(out_dir, exist_ok=True)
        torch.save(net1.state_dict(), os.path.join(out_dir, "net.pt"))
        torch.save(t2.state_dict(), os.path.join(out_dir, "t2.pt"))
        compat = L._opt_compat_dict(
            g_names, g_shapes, 1e-3, 1e-4, no_decay_1d, True, (1.0, 1.0, 1.0), False, False, L._bn_stats_crc(net1, t2)
        )
        torch.save({"compat": compat, "state_dict": opt.state_dict()}, os.path.join(out_dir, "opt.pt"))
        L.export_onnx(trunk, t2, out_dir, dev, lview_v2=True, n_scalars=n_scalars, lv_slots=lv_slots)

        if strip_lv_slots_meta:
            lat_p = os.path.join(out_dir, "lattice.json")
            with open(lat_p) as f:
                lat = json.load(f)
            lat.pop("lv_slots", None)
            with open(lat_p, "w") as f:
                json.dump(lat, f)

        meta = {
            "t1_arch": "pos:16x2",
            "arch": "12x2",
            "lview": True,
            "lview_v2": True,
            "norm": "bn",
            "sparse_planes": SL.SPARSE_PLANES,
            "n_scalars": n_scalars,
            "gpool": True,
            "gpool_se": True,
            "hex_planes": hex_planes,
            "kid_move_gather": kid_move_gather,
            "energy_arch": "conv3x3_pool",
        }
        if not strip_lv_slots_meta:
            meta["lv_slots"] = lv_slots
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta, f)
        return net1, trunk, t2
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved


class TestExileSlot(unittest.TestCase):
    def setUp(self):
        self.dev = torch.device("cpu")

    def test_constants_and_lv_slots_of(self):
        self.assertEqual(SL.SPARSE_PLANES, 26)
        self.assertEqual(L.LV_FATE_OFF, 0)
        self.assertEqual(L.LV_MOVE_OFF, 3)
        self.assertEqual(L.LV_SPAWN_OFF, 40)
        self.assertEqual(L.LV_SLOTS_V46, 46)
        self.assertEqual(L.LV_EXILE_SLOT, 46)
        self.assertEqual(L.LV_SLOTS, 47)
        self.assertEqual(L.VALID_LV_SLOTS, (46, 47))

        self.assertEqual(L.lv_slots_of({}), 46)
        self.assertEqual(L.lv_slots_of(None), 46)
        self.assertEqual(L.lv_slots_of({"lview": True}), 46)
        self.assertEqual(L.lv_slots_of({"lv_slots": 46}), 46)
        self.assertEqual(L.lv_slots_of({"lv_slots": 47}), 47)
        for bad in (37, 45, 48, 0):
            with self.assertRaises(ValueError):
                L.lv_slots_of({"lv_slots": bad})

        # Export hybrid stage_slot_mask supports both 46 and 47 slots
        m46 = EHT.stage_slot_mask("fates,moves", 46)
        self.assertEqual(tuple(m46.shape), (1, SL.CELLS * 46))
        m47 = EHT.stage_slot_mask("moves,exile", 47)
        self.assertEqual(tuple(m47.shape), (1, SL.CELLS * 47))
        m47_cell0 = m47[0, :47]
        self.assertEqual(float(m47_cell0[46]), 1.0)
        self.assertEqual(float(m47_cell0[0]), 0.0)

    def test_translate_t2_92_to_94_and_guards(self):
        torch.manual_seed(7)
        t2_46 = L.T2Net(16, 12, 1, lview=True, energy_arch="conv3x3_pool", n_scalars=16, lv_slots=46)
        # Fill distinct non-zero weights/biases so every row shift is verified
        with torch.no_grad():
            t2_46.kid.weight.copy_(torch.arange(92 * 12, dtype=torch.float32).reshape(92, 12, 1, 1) * 0.01)
            t2_46.kid.bias.copy_(torch.linspace(-1.0, 2.0, 92))
        sd_46 = {k: v.clone() for k, v in t2_46.state_dict().items()}

        # 1. Explicit 92 -> 94 (both default lv_slots=None and lv_slots=47)
        for target_lvs in (None, 47):
            sd_47 = L.translate_t2(sd_46, lview=True, c_trunk=16, n_scalars=16, lv_slots=target_lvs)
            self.assertEqual(tuple(sd_47["kid.weight"].shape), (94, 12, 1, 1))
            self.assertEqual(tuple(sd_47["kid.bias"].shape), (94,))
            # Policy rows 0..45 unchanged
            torch.testing.assert_close(sd_47["kid.weight"][:46], sd_46["kid.weight"][:46], rtol=0, atol=0)
            torch.testing.assert_close(sd_47["kid.bias"][:46], sd_46["kid.bias"][:46], rtol=0, atol=0)
            # Policy row 46: cloned from stay-policy row old[3] with bias old[3] - 4.0 (strictly relative!)
            torch.testing.assert_close(sd_47["kid.weight"][46], sd_46["kid.weight"][3], rtol=0, atol=0)
            self.assertAlmostEqual(float(sd_47["kid.bias"][46].item()), float(sd_46["kid.bias"][3].item()) - 4.0, places=6)
            # Old value rows 46..92 shifted to 47..93 unchanged
            torch.testing.assert_close(sd_47["kid.weight"][47:93], sd_46["kid.weight"][46:92], rtol=0, atol=0)
            torch.testing.assert_close(sd_47["kid.bias"][47:93], sd_46["kid.bias"][46:92], rtol=0, atol=0)
            # Value row 93: copied from stay-value row old[46 + 3] = old[49], bias - 1.5 (NEVER 0.0!)
            torch.testing.assert_close(sd_47["kid.weight"][93], sd_46["kid.weight"][49], rtol=0, atol=0)
            self.assertAlmostEqual(float(sd_47["kid.bias"][93].item()), float(sd_46["kid.bias"][49].item()) - 1.5, places=6)
            self.assertNotEqual(float(sd_47["kid.bias"][93].item()), 0.0)
            # Confirm we did NOT fall into the 37-slot branch (inp.0.weight & vfc.2 unchanged!)
            torch.testing.assert_close(sd_47["inp.0.weight"], sd_46["inp.0.weight"], rtol=0, atol=0)
            torch.testing.assert_close(sd_47["vfc.2.weight"], sd_46["vfc.2.weight"], rtol=0, atol=0)

        # 2. 92 -> 92 when lv_slots=46 explicitly requested
        sd_same = L.translate_t2(sd_46, lview=True, c_trunk=16, n_scalars=16, lv_slots=46)
        self.assertEqual(tuple(sd_same["kid.weight"].shape), (92, 12, 1, 1))
        torch.testing.assert_close(sd_same["kid.weight"], sd_46["kid.weight"], rtol=0, atol=0)

        # 3. 94 -> 92 narrowing refuses cleanly (never falls into 37-slot branch)
        sd_47_ref = L.translate_t2(sd_46, lview=True, c_trunk=16, n_scalars=16, lv_slots=47)
        with self.assertRaises(ValueError):
            L.translate_t2(sd_47_ref, lview=True, c_trunk=16, n_scalars=16, lv_slots=46)

        # 4. Legacy 37-slot (74 rows) -> 47-slot (94 rows)
        t2_37 = L.T2Net(16, 12, 1, lview=False, n_scalars=16)
        with torch.no_grad():
            t2_37.kid.weight[0].fill_(0.25)
            t2_37.kid.bias[0] = -3.2
        sd_37 = {k: v.clone() for k, v in t2_37.state_dict().items()}
        sd_37_to_47 = L.translate_t2(sd_37, lview=True, c_trunk=16, n_scalars=16, lv_slots=47)
        self.assertEqual(tuple(sd_37_to_47["kid.weight"].shape), (94, 12, 1, 1))
        torch.testing.assert_close(sd_37_to_47["kid.weight"][46], sd_37_to_47["kid.weight"][3], rtol=0, atol=0)
        self.assertAlmostEqual(
            float(sd_37_to_47["kid.bias"][46].item()),
            float(sd_37_to_47["kid.bias"][3].item()) - 4.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(sd_37_to_47["kid.bias"][93].item()),
            float(sd_37_to_47["kid.bias"][47 + 3].item()) - 1.5,
            places=6,
        )

    def test_t2set_slot_validation_and_filtering(self):
        recs = np.zeros(2, dtype=L.T2_DTYPE)
        recs["rn"] = 1
        recs["nn"] = 1
        recs["sink"] = 1
        recs["stage"] = [1, 1]  # Stage::Moves
        recs["kids"] = [2, 2]
        recs["n"] = 10.0
        recs["q"] = 0.5

        kids = np.zeros(4, dtype=L.KID_DTYPE)
        kids["cell"] = [1, 1, 2, 2]
        kids["slot"] = [3, 46, 5, 46]
        kids["n"] = [6.0, 4.0, 7.0, 3.0]
        kids["q"] = [0.55, 0.30, 0.60, 0.25]

        # 47-slot T2Set keeps all 4 kids including slot 46 (marked -1 in kslot_old for legacy 37-slot teacher)
        ds47 = L.T2Set(recs, kids, self.dev, slots=47)
        self.assertEqual(ds47.slots, 47)
        self.assertEqual(ds47.nkids.tolist(), [2, 2])
        self.assertEqual(ds47.kflat.tolist(), [1 * 47 + 3, 1 * 47 + 46, 2 * 47 + 5, 2 * 47 + 46])
        self.assertEqual(ds47.kslot_old.tolist(), [0, -1, 2, -1])

        # 46-slot T2Set cleanly filters out slot == 46 kids without mutating caller's recs
        ds46 = L.T2Set(recs, kids, self.dev, slots=46)
        self.assertEqual(ds46.slots, 46)
        self.assertEqual(recs["kids"].tolist(), [2, 2])  # caller array untouched
        self.assertEqual(ds46.nkids.tolist(), [1, 1])
        self.assertEqual(ds46.off.tolist(), [0, 1])
        self.assertEqual(ds46.kflat.tolist(), [1 * 46 + 3, 2 * 46 + 5])

        # Out-of-range slot 47 raises ValueError for both 46 and 47
        bad_kids = kids.copy()
        bad_kids["slot"][1] = 47
        with self.assertRaises(ValueError):
            L.T2Set(recs, bad_kids, self.dev, slots=47)
        with self.assertRaises(ValueError):
            L.T2Set(recs, bad_kids, self.dev, slots=46)

    def test_teacher_46_to_student_47_exile_target_synthesis(self):
        """46-slot lview teacher (and legacy 37-slot teacher) training a 47-slot student must synthesize
        exile policy logit=-4.0 and value=stay_vlog-1.5, NEVER clamping onto spawn slot 45 or move slot 36."""
        b = 2
        cells = SL.CELLS
        # Distinct synthetic teacher outputs: make slot 45 (Spawn Ghost) extreme (+9.0 / +7.0) and stay slot 3 known!
        tlog = torch.zeros(b, cells, 46, dtype=torch.float32)
        tvlog = torch.zeros(b, cells, 46, dtype=torch.float32)
        tlog[:, :, 3] = 1.25   # stay policy logit
        tlog[:, :, 5] = 0.75   # move slot 5 policy logit
        tlog[:, :, 45] = 9.0   # Spawn Ghost policy logit (MUST NOT leak into exile!)
        tvlog[:, :, 3] = 0.80  # stay value logit
        tvlog[:, :, 5] = 0.40
        tvlog[:, :, 45] = 7.0  # Spawn Ghost value logit (MUST NOT leak into exile!)

        tlog_flat = tlog.reshape(b, cells * 46)
        tvlog_flat = tvlog.reshape(b, cells * 46)
        rec_of = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        kcell = torch.tensor([1, 1, 2, 2], dtype=torch.long)
        kslot = torch.tensor([3, 46, 5, 46], dtype=torch.long)
        flat = kcell * 47 + kslot

        tl, tvl = L._lview_teacher_targets(tlog_flat, tvlog_flat, rec_of, kcell, flat, ds_slots=47, t_slots=46)
        # Non-exile slots match exact teacher slots 3 and 5
        self.assertAlmostEqual(float(tl[0]), 1.25, places=6)
        self.assertAlmostEqual(float(tl[2]), 0.75, places=6)
        self.assertAlmostEqual(float(tvl[0]), 0.80, places=6)
        self.assertAlmostEqual(float(tvl[2]), 0.40, places=6)
        # Exile kids (indices 1 and 3) get stay_logit - 4.0 and stay_vlog - 1.5 = 0.80 - 1.5 = -0.70 (NEVER 9.0 / 7.0!)
        self.assertAlmostEqual(float(tl[1]), 1.25 + L.EXILE_POLICY_INIT_BIAS, places=6)
        self.assertAlmostEqual(float(tl[3]), 1.25 + L.EXILE_POLICY_INIT_BIAS, places=6)
        self.assertAlmostEqual(float(tvl[1]), 0.80 + L.EXILE_VALUE_BIAS_MARGIN, places=6)
        self.assertAlmostEqual(float(tvl[3]), 0.80 + L.EXILE_VALUE_BIAS_MARGIN, places=6)

        # Also verify end-to-end losses() with a 46-slot teacher and 47-slot student matches exact synthesized targets!
        torch.manual_seed(31)
        net_t = L.build_t1("pos:16x2", n_scalars=22).eval()
        trunk_t = L.Trunk(net_t).eval()
        t2_t = L.T2Net(16, 12, 1, lview=True, n_scalars=22, lv_slots=46).eval()
        with torch.no_grad():
            # Force teacher's slot 45 (Spawn Ghost) to huge bias to prove losses() does NOT depend on slot 45!
            t2_t.kid.bias[45] = 100.0
            t2_t.kid.bias[46 + 45] = 100.0

        net_s = L.build_t1("pos:16x2", n_scalars=22).eval()
        trunk_s = L.Trunk(net_s).eval()
        t2_s = L.T2Net(16, 12, 1, lview=True, n_scalars=22, lv_slots=47).eval()

        recs = np.zeros(2, dtype=L.T2_DTYPE)
        recs["rn"] = 1
        recs["nn"] = 1
        recs["sink"] = 1
        recs["stage"] = [1, 1]
        recs["kids"] = [2, 2]
        recs["n"] = 10.0
        recs["q"] = 0.5
        kids = np.zeros(4, dtype=L.KID_DTYPE)
        kids["cell"] = [1, 1, 2, 2]
        kids["slot"] = [3, 46, 5, 46]
        kids["n"] = [6.0, 4.0, 7.0, 3.0]
        kids["q"] = [0.55, 0.30, 0.60, 0.25]
        ds47 = L.T2Set(recs, kids, self.dev, slots=47)
        ds47.teacher = (trunk_t, t2_t)
        ds47.teacher_lview = True

        idx = torch.tensor([0, 1], dtype=torch.long)
        with torch.no_grad():
            lp1, lv1, ln1, ht1 = L.losses(trunk_s, t2_s, ds47, idx)
            # Flip teacher's Spawn Ghost slot 45 wildly; student losses MUST be bit-identical!
            t2_t.kid.bias[45] = -100.0
            t2_t.kid.bias[46 + 45] = -100.0
            lp2, lv2, ln2, ht2 = L.losses(trunk_s, t2_s, ds47, idx)
        self.assertAlmostEqual(float(lp1), float(lp2), places=6)
        self.assertAlmostEqual(float(lv1), float(lv2), places=6)
        self.assertAlmostEqual(float(ln1), float(ln2), places=6)
        self.assertAlmostEqual(float(ht1), float(ht2), places=6)

        # Also verify legacy 37-slot teacher target synthesis for kslot_old == -1
        tlog37 = torch.zeros(b, cells, L.SLOTS, dtype=torch.float32)
        tvlog37 = torch.zeros(b, cells, L.SLOTS, dtype=torch.float32)
        tlog37[:, :, 0] = 1.1
        tvlog37[:, :, 0] = 0.6
        tlog37[:, :, 36] = 99.0
        tvlog37[:, :, 36] = 99.0
        tl37, tvl37 = L._old_teacher_targets(
            tlog37.reshape(b, cells * L.SLOTS),
            tvlog37.reshape(b, cells * L.SLOTS),
            rec_of,
            kcell,
            torch.tensor([0, -1, 2, -1], dtype=torch.long),
        )
        self.assertAlmostEqual(float(tl37[1]), 1.1 + L.EXILE_POLICY_INIT_BIAS, places=6)
        self.assertAlmostEqual(float(tvl37[1]), 0.6 + L.EXILE_VALUE_BIAS_MARGIN, places=6)

    def test_distill_load_nets_preserves_slots_and_add_exile_omits_stale_cdf2(self):
        """Verify minions_policy_distill.load_nets preserves 46-slot & 47-slot layouts without silent widening,
        and add_exile_slot.py omits stale 46-slot cdf2*.pt files."""
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            with tempfile.TemporaryDirectory() as tmp:
                src = os.path.join(tmp, "s16_k46")
                dst = os.path.join(tmp, "s16_k47")
                _make_synthetic_ckpt(src, self.dev, n_scalars=16, lv_slots=46, strip_lv_slots_meta=True, seed=55)
                # Plant a stale 46-slot cdf2_sh4.pt file in src
                torch.save({"dummy": torch.zeros(46)}, os.path.join(src, "cdf2_sh4.pt"))

                _, t2_base_46, _, _ = MPD.load_nets(src, self.dev)
                self.assertEqual(t2_base_46.slots, 46)
                self.assertEqual(t2_base_46.n_scalars, 16)

                res = AES.upgrade_checkpoint(src, dst_dir=dst, verify=True, tol=1e-6)
                self.assertEqual(res["omitted_cdf2_files"], ["cdf2_sh4.pt"])
                self.assertFalse(os.path.exists(os.path.join(dst, "cdf2_sh4.pt")))

                _, t2_base_47, _, _ = MPD.load_nets(dst, self.dev)
                self.assertEqual(t2_base_47.slots, 47)
                self.assertEqual(t2_base_47.n_scalars, 16)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    def test_add_exile_slot_synthetic_both_scalars_and_opt_step(self):
        """Test add_exile_slot.py on synthetic 46-slot checkpoints (both n_scalars=16 and 22),
        opt.pt widening + 1 AdamW step, load_teacher_models, double-widen refusal, and src immutability."""
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            for n_scalars in (16, 22):
                with tempfile.TemporaryDirectory() as tmp:
                    src = os.path.join(tmp, f"src_s{n_scalars}_k46")
                    dst = os.path.join(tmp, f"dst_s{n_scalars}_k47")
                    _make_synthetic_ckpt(
                        src,
                        self.dev,
                        n_scalars=n_scalars,
                        lv_slots=46,
                        strip_lv_slots_meta=(n_scalars == 16),
                        seed=100 + n_scalars,
                    )

                    # Legacy detection without "lv_slots" key defaults to 46
                    self.assertEqual(L.lv_slots_of(src), 46)
                    self.assertEqual(L.lv_slots_of(os.path.join(src, "t2.pt")), 46)

                    # Refuse in-place mutation without --in-place
                    with self.assertRaises(ValueError):
                        AES.upgrade_checkpoint(src, dst_dir=src, in_place=False)

                    # Run out-of-place surgery + built-in PyTorch & ONNX Runtime CPU verification
                    res = AES.upgrade_checkpoint(src, dst_dir=dst, verify=True, tol=1e-6)
                    self.assertEqual(res["sparse_planes"], 26)
                    self.assertEqual(res["n_scalars"], n_scalars)
                    self.assertEqual(res["lv_slots"], 47)
                    self.assertLessEqual(res["verify"]["pytorch_fp64_max_diff"], 1e-12)
                    self.assertLessEqual(res["verify"]["pytorch_fp32_max_diff"], 1e-6)
                    self.assertLessEqual(res["verify"]["onnx_max_diff"], 1e-6)
                    self.assertLessEqual(res["verify"]["pytorch_exile_logit_err"], 1e-6)
                    self.assertLessEqual(res["verify"]["onnx_exile_logit_err"], 1e-6)
                    self.assertGreater(res["verify"]["pytorch_stay_minus_exile_min"], 0.0)
                    self.assertGreater(res["verify"]["onnx_stay_minus_exile_min"], 0.0)

                    # net.pt and tier1.onnx are byte-for-byte identical!
                    self.assertTrue(filecmp.cmp(os.path.join(src, "net.pt"), os.path.join(dst, "net.pt"), shallow=False))
                    self.assertTrue(filecmp.cmp(os.path.join(src, "tier1.onnx"), os.path.join(dst, "tier1.onnx"), shallow=False))

                    # meta.json & lattice.json carry lv_slots=47 and preserve n_scalars
                    for fn in ("meta.json", "lattice.json"):
                        with open(os.path.join(dst, fn)) as f:
                            d = json.load(f)
                        self.assertEqual(d["lv_slots"], 47)
                        self.assertEqual(d["n_scalars"], n_scalars)
                        self.assertEqual(d["sparse_planes"], 26)
                    self.assertEqual(L.lv_slots_of(dst), 47)

                    # load_teacher_models loads both 46-slot src and 47-slot dst cleanly
                    _, tt2_46, _, info_46 = L.load_teacher_models(src, self.dev, need_t2=True)
                    _, tt2_47, _, info_47 = L.load_teacher_models(dst, self.dev, need_t2=True)
                    self.assertEqual(tt2_46.slots, 46)
                    self.assertEqual(info_46["lv_slots"], 46)
                    self.assertEqual(tt2_47.slots, 47)
                    self.assertEqual(info_47["lv_slots"], 47)

                    # Refuse double-widening
                    with self.assertRaises(ValueError):
                        AES.upgrade_checkpoint(dst, dst_dir=os.path.join(tmp, "k47_again"))

                    # Verify opt.pt warm-load (both pre-widened dst/opt.pt AND auto-widening raw src/opt.pt!)
                    net47 = L.build_t1("pos:16x2", n_scalars=n_scalars).to(self.dev)
                    net47.load_state_dict(torch.load(os.path.join(dst, "net.pt"), map_location="cpu", weights_only=False))
                    t2_47 = L.T2Net(
                        16, 12, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True, n_scalars=n_scalars, lv_slots=47
                    ).to(self.dev)
                    t2_47.load_state_dict(torch.load(os.path.join(dst, "t2.pt"), map_location="cpu", weights_only=False))
                    trunk47 = L.Trunk(net47).to(self.dev)

                    mn47 = [(f"t2.{n}", p) for n, p in t2_47.named_parameters()] + [(f"net1.{n}", p) for n, p in net47.named_parameters()]
                    g47, gn47, gs47, _ = L._build_opt_groups([("main", mn47, 1e-3)], 1e-4, True)
                    compat47 = L._opt_compat_dict(
                        gn47, gs47, 1e-3, 1e-4, True, True, (1.0, 1.0, 1.0), False, False, L._bn_stats_crc(net47, t2_47)
                    )

                    # 1. Auto-widening raw 46-slot src/opt.pt inside _try_load_opt_init
                    opt_auto = torch.optim.AdamW(g47, lr=1e-3, weight_decay=1e-4)
                    loaded_auto, msg_auto = L._try_load_opt_init(opt_auto, os.path.join(src, "opt.pt"), compat47, self.dev)
                    self.assertTrue(loaded_auto, msg_auto)
                    self.assertIn("LV_EXILE_SLOT=46", msg_auto)

                    # 2. Pre-widened dst/opt.pt warm-load + exact AdamW state checks + 1 AdamW step
                    opt47 = torch.optim.AdamW(g47, lr=1e-3, weight_decay=1e-4)
                    loaded, msg = L._try_load_opt_init(opt47, os.path.join(dst, "opt.pt"), compat47, self.dev)
                    self.assertTrue(loaded, msg)

                    for p in (t2_47.kid.weight, t2_47.kid.bias):
                        st = opt47.state[p]
                        self.assertEqual(float(st["exp_avg"][46].abs().max().item()), 0.0)
                        self.assertEqual(float(st["exp_avg"][93].abs().max().item()), 0.0)
                        torch.testing.assert_close(st["exp_avg_sq"][46], st["exp_avg_sq"][3], rtol=0, atol=0)
                        torch.testing.assert_close(st["exp_avg_sq"][93], st["exp_avg_sq"][47 + 3], rtol=0, atol=0)

                    # Run 1 actual AdamW step touching slot 46
                    pre_w46 = t2_47.kid.weight[46].detach().clone()
                    net47.train()
                    t2_47.train()
                    x = torch.randn(4, SL.SPARSE_DIM + n_scalars)
                    h, v1 = trunk47(x)
                    lg, vl, v2, ex = t2_47(h, x)
                    loss = v1.pow(2).mean() + lg.pow(2).mean() + vl.pow(2).mean() + v2.pow(2).mean() + ex.pow(2).mean()
                    opt47.zero_grad()
                    loss.backward()
                    opt47.step()
                    self.assertTrue(torch.isfinite(t2_47.kid.weight).all())
                    self.assertTrue(torch.isfinite(t2_47.kid.bias).all())
                    self.assertGreater(float((t2_47.kid.weight[46] - pre_w46).abs().max().item()), 0.0)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    def test_simultaneous_mp_and_exile_opt_autowiden(self):
        """Verify _try_load_opt_init composes widen_opt_payload_for_mp + widen_opt_payload_for_exile
        when jumping directly from a (16-scalar, 46-slot) checkpoint to (22-scalar, 47-slot)."""
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            with tempfile.TemporaryDirectory() as tmp:
                src = os.path.join(tmp, "s16_k46")
                _make_synthetic_ckpt(src, self.dev, n_scalars=16, lv_slots=46, seed=77)

                net22 = L.build_t1("pos:16x2", n_scalars=22).to(self.dev)
                sd1 = L.pos_from_res(torch.load(os.path.join(src, "net.pt"), map_location="cpu", weights_only=False), n_scalars=22)
                net22.load_state_dict(sd1)
                t2_22_47 = L.T2Net(16, 12, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True, n_scalars=22, lv_slots=47).to(self.dev)
                sd2 = L.translate_t2(torch.load(os.path.join(src, "t2.pt"), map_location="cpu", weights_only=False), True, c_trunk=16, n_scalars=22, lv_slots=47)
                t2_22_47.load_state_dict(sd2)

                mn = [(f"t2.{n}", p) for n, p in t2_22_47.named_parameters()] + [(f"net1.{n}", p) for n, p in net22.named_parameters()]
                g, gn, gs, _ = L._build_opt_groups([("main", mn, 1e-3)], 1e-4, True)
                opt = torch.optim.AdamW(g, lr=1e-3, weight_decay=1e-4)
                compat = L._opt_compat_dict(
                    gn, gs, 1e-3, 1e-4, True, True, (1.0, 1.0, 1.0), False, False, L._bn_stats_crc(net22, t2_22_47)
                )
                loaded, msg = L._try_load_opt_init(opt, os.path.join(src, "opt.pt"), compat, self.dev)
                self.assertTrue(loaded, msg)
                self.assertIn("MP scalars=22", msg)
                self.assertIn("LV_EXILE_SLOT=46", msg)
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    def test_relative_exile_logit_immune_to_negative_drift_and_move_gather(self):
        """Even when move logits drift strongly negative (-10) and MoveGather self-cell dot is -6,
        exile logit tracks stay_logit - 4.0 and exile_val < stay_val 100% everywhere (PyTorch + ONNX)."""
        saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
        try:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
            with tempfile.TemporaryDirectory() as tmp:
                src = os.path.join(tmp, "drifted_s16_k46")
                dst_mp = os.path.join(tmp, "drifted_s22_k46")
                dst_ex = os.path.join(tmp, "drifted_s22_k47")
                _, _, t2_46 = _make_synthetic_ckpt(src, self.dev, n_scalars=16, lv_slots=46, kid_move_gather=True, seed=91)
                # Force extreme negative move logit drift and large non-zero MoveGather weights!
                with torch.no_grad():
                    t2_46.kid.bias[L.LV_MOVE_OFF : L.LV_MOVE_OFF + 37].fill_(-10.0)
                    t2_46.move_gather.q.weight.normal_(mean=0.0, std=2.0)
                    t2_46.move_gather.k.weight.normal_(mean=0.0, std=2.0)
                torch.save(t2_46.state_dict(), os.path.join(src, "t2.pt"))
                os.remove(os.path.join(src, "opt.pt"))
                os.remove(os.path.join(src, "tier2.onnx"))

                AMP.upgrade_checkpoint(src, dst_dir=dst_mp, verify=True, tol=1e-6)
                res = AES.upgrade_checkpoint(dst_mp, dst_dir=dst_ex, verify=True, tol=1e-6)
                self.assertLessEqual(res["verify"]["pytorch_exile_logit_err"], 1e-6)
                self.assertLessEqual(res["verify"]["onnx_exile_logit_err"], 1e-6)
                self.assertLessEqual(res["verify"]["pytorch_kid_val_delta_err"], 1e-6)
                self.assertEqual(res["verify"]["pytorch_exile_lt_stay_frac"], 1.0)
                self.assertEqual(res["verify"]["onnx_exile_lt_stay_frac"], 1.0)
                # Verify bootstrap_match_equity propagated through add_mp_scalars -> add_exile_slot
                for fn in ("meta.json", "lattice.json"):
                    with open(os.path.join(dst_ex, fn)) as f:
                        self.assertTrue(json.load(f)["bootstrap_match_equity"])
        finally:
            SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    @unittest.skipUnless(SL.N == 10 and os.path.isdir(GEN514_DIR), "requires MINIONS_N=10 and real gen514 checkpoint")
    def test_gen514_exile_surgery_and_chained_mp_plus_exile(self):
        """Test add_exile_slot.py --verify on real gen514 (16-scalar -> 47-slot) AND chained
        add_mp_scalars.py -> add_exile_slot.py (16-scalar 46-slot -> 22-scalar 47-slot),
        never mutating gen514 and deleting all scratch dirs after."""
        with tempfile.TemporaryDirectory(prefix="test_gen514_exile_") as tmp:
            # 1. Direct gen514 (16-scalar, 46-slot) -> (16-scalar, 47-slot)
            dst_ex47 = os.path.join(tmp, "gen514_ex47")
            res1 = AES.upgrade_checkpoint(GEN514_DIR, dst_dir=dst_ex47, verify=True, tol=1e-6)
            self.assertEqual(res1["sparse_planes"], 26)
            self.assertEqual(res1["n_scalars"], 16)
            self.assertEqual(res1["lv_slots"], 47)
            self.assertLessEqual(res1["verify"]["pytorch_fp64_max_diff"], 1e-12)
            self.assertLessEqual(res1["verify"]["pytorch_fp32_max_diff"], 1e-6)
            self.assertLessEqual(res1["verify"]["onnx_max_diff"], 1e-6)
            self.assertLessEqual(res1["verify"]["pytorch_exile_logit_err"], 1e-5)
            self.assertLessEqual(res1["verify"]["onnx_exile_logit_err"], 1e-5)
            self.assertLessEqual(res1["verify"]["pytorch_kid_val_delta_err"], 1e-5)
            self.assertGreater(res1["verify"]["pytorch_stay_minus_exile_min"], 0.0)
            self.assertGreater(res1["verify"]["onnx_stay_minus_exile_min"], 0.0)
            self.assertEqual(res1["verify"]["pytorch_exile_lt_stay_frac"], 1.0)
            self.assertEqual(res1["verify"]["onnx_exile_lt_stay_frac"], 1.0)
            self.assertTrue(filecmp.cmp(os.path.join(GEN514_DIR, "net.pt"), os.path.join(dst_ex47, "net.pt"), shallow=False))
            self.assertTrue(filecmp.cmp(os.path.join(GEN514_DIR, "tier1.onnx"), os.path.join(dst_ex47, "tier1.onnx"), shallow=False))
            with open(os.path.join(dst_ex47, "lattice.json")) as f:
                self.assertFalse(json.load(f).get("bootstrap_match_equity", False))

            # 2. Chained: gen514 -> add_mp_scalars (22-scalar, 46-slot) -> add_exile_slot (22-scalar, 47-slot)
            dst_mp22 = os.path.join(tmp, "gen514_mp22")
            res_mp = AMP.upgrade_checkpoint(GEN514_DIR, dst_dir=dst_mp22, verify=True, tol=1e-6)
            self.assertEqual(res_mp["n_scalars"], 22)
            with open(os.path.join(dst_mp22, "lattice.json")) as f:
                lat_mp = json.load(f)
            self.assertEqual(lat_mp["n_scalars"], 22)
            self.assertEqual(lat_mp["lv_slots"], 46)
            self.assertTrue(lat_mp["bootstrap_match_equity"])

            dst_both = os.path.join(tmp, "gen514_mp22_ex47")
            res_both = AES.upgrade_checkpoint(dst_mp22, dst_dir=dst_both, verify=True, tol=1e-6)
            self.assertEqual(res_both["sparse_planes"], 26)
            self.assertEqual(res_both["n_scalars"], 22)
            self.assertEqual(res_both["lv_slots"], 47)
            self.assertLessEqual(res_both["verify"]["pytorch_fp64_max_diff"], 1e-12)
            self.assertLessEqual(res_both["verify"]["pytorch_fp32_max_diff"], 1e-6)
            self.assertLessEqual(res_both["verify"]["onnx_max_diff"], 1e-6)
            self.assertLessEqual(res_both["verify"]["pytorch_exile_logit_err"], 1e-5)
            self.assertLessEqual(res_both["verify"]["onnx_exile_logit_err"], 1e-5)
            self.assertLessEqual(res_both["verify"]["pytorch_kid_val_delta_err"], 1e-5)
            self.assertGreater(res_both["verify"]["pytorch_stay_minus_exile_min"], 0.0)
            self.assertGreater(res_both["verify"]["onnx_stay_minus_exile_min"], 0.0)
            self.assertEqual(res_both["verify"]["pytorch_exile_lt_stay_frac"], 1.0)
            self.assertEqual(res_both["verify"]["onnx_exile_lt_stay_frac"], 1.0)
            self.assertTrue(filecmp.cmp(os.path.join(dst_mp22, "net.pt"), os.path.join(dst_both, "net.pt"), shallow=False))
            self.assertTrue(filecmp.cmp(os.path.join(dst_mp22, "tier1.onnx"), os.path.join(dst_both, "tier1.onnx"), shallow=False))

            for fn in ("meta.json", "lattice.json"):
                with open(os.path.join(dst_both, fn)) as f:
                    d = json.load(f)
                self.assertEqual(d["sparse_planes"], 26)
                self.assertEqual(d["n_scalars"], 22)
                self.assertEqual(d["lv_slots"], 47)
                self.assertTrue(d["bootstrap_match_equity"])


if __name__ == "__main__":
    unittest.main()
