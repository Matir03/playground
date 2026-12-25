#!/usr/bin/env python3
"""CPU-only unit & ONNX parity test suite for Generaling & Multi-Board neural modules.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`). Verifies:
  (a) `BoardAgg`: bit-exact `0.0` for `B = 1` leave-one-out & exact permutation invariance for `B = 2..5`.
  (b) `CurriedBoardEbm`: strict monotonicity of `F_theta` & `logit_f` in `(-m_b_adj, inc_me, -reb_opp)`,
      direct `z'_b` prediction (zero `z + delta` skip), plus `pareto_cdf_loss`, `z_next_loss`,
      `proposal_fkl_loss`, `vicreg_loss`, and shift-invariance of `gen_energy_loss` (`--energy-var-l2 5e-3`).
  (c) Exact `max_abs_diff < 1e-6` between PyTorch forward and ONNX Runtime CPU (`onnx.checker` +
      `uint8_init == 0` + TRT-10 UINT8 op #1 rule + zero forbidden ops) on ALL 6 ONNX graphs
      (`tier1_board.onnx`, `tier1_world_head.onnx`, `tier2.onnx`, `tier2_energy.onnx`,
       `gen_core.onnx`, `board_ebm.onnx`), including **mixed-context shared-trunk
      (`>= 2` distinct nonzero `film_gb` rows sharing the same `hidx`/`pub_idx`)** and
      production `fp16_io=True` verification.
  (d) `ScaledSpellEncoder`: bit-exact `0.0` parity at `offer_total == 2` vs legacy `SpellEncoder`
      and bounded channel-3 `bmm` norm at `offer_total == 8` (and `24`).
  (e) Zero BatchNorm in all new modules (`GeneralingBundle`) and lossless `w_scal_global` folding.

Run:
  CUDA_VISIBLE_DEVICES="" python/.venv/bin/python python/test_generaling_nets.py
"""

import copy
import inspect
import itertools
import math
import os
import sys
import tempfile
import unittest

# Strictly CPU-only before importing torch / onnxruntime
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("MINIONS_N", "10")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import onnx
import onnxruntime as ort
import torch

import minions_generaling_nets as GN
import minions_lattice_learner as L
import minions_steps_learner as SL
import reexport_arb24_fast as REX
import upgrade_to_generaling as UG


def _build_tiny_spell_models(seed=12345):
    """Build a small Full-46 Spell-Era `(t0, net1, trunk, t2)` stack (`t1_split_world=True`,
    `s50/k104/d20/dur21/flags8`, `pos:128x2` + `48x2`) on CPU for fast exact parity testing."""
    saved = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
    try:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
        torch.manual_seed(seed)
        d_unit = L.D_UNIT_SPELLS_FULL  # 20
        ns = L.N_GLOBAL_SCALARS_S50  # 50
        ls = L.LV_SLOTS_SPELLS_K104  # 104
        dur_dim = L.DUR_FEAT_DIM_FULL  # 21
        fl_dim = L.FLAGS_DIM_FULL  # 8

        t0 = L.RosterT0Net(d_unit=d_unit).eval()
        net1 = L.build_t1_arb(
            "pos:128x2",
            hex_planes=False,
            rich_head=False,
            pos_tf=0,
            d_unit=d_unit,
            n_global_scalars=ns,
            per_side_necro=True,
            dur_feat_dim=dur_dim,
            t1_split_world=True,
        ).eval()
        trunk = L.TrunkArb(net1, update_unused_head_bn=True).eval()
        t2 = L.T2NetArb(
            128,
            48,
            2,
            lview=True,
            heads=0,
            energy_arch="conv3x3_pool",
            vhead_res=False,
            kid_move_gather=True,
            kid_adv=False,
            d_unit=d_unit,
            n_global_scalars=ns,
            per_side_necro=True,
            lv_slots=ls,
            dur_feat_dim=dur_dim,
            flags_dim=fl_dim,
        ).eval()

        # Populate non-trivial eval BN stats & non-zero receiving weights so every branch is active!
        with torch.no_grad():
            for mod in (net1, t2):
                for m in mod.modules():
                    if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                        m.running_mean.uniform_(-0.3, 0.3)
                        m.running_var.uniform_(0.5, 2.0)
                        m.weight.uniform_(0.7, 1.3)
                        m.bias.uniform_(-0.2, 0.2)
            # Non-zero receiving projections so spells, durations, and global scalars genuinely affect outputs
            net1.rdur_proj.weight.normal_(0.0, 0.05)
            t2.ctx_to_inp.weight.normal_(0.0, 0.05)
            t2.rdur_to_inp.weight.normal_(0.0, 0.05)
            t2.ndur_to_inp.weight.normal_(0.0, 0.05)
            t2.spell_to_inp.weight.normal_(0.0, 0.05)
            t2.kid.weight[:ls].normal_(0.0, 0.05)
            t2.kid.bias[:ls].normal_(0.0, 0.05)
            t2.spell_gather.q_dur.weight.normal_(0.0, 0.05)
            t2.spell_gather.q_pick.weight.normal_(0.0, 0.05)
            t2.spell_gather.b_proj.weight.normal_(0.0, 0.05)
    finally:
        SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved

    cfg = {
        "d_unit": L.D_UNIT_SPELLS_FULL,
        "n_global_scalars": L.N_GLOBAL_SCALARS_S50,
        "per_side_necro": True,
        "lv_slots": L.LV_SLOTS_SPELLS_K104,
        "flags_dim": L.FLAGS_DIM_FULL,
        "dur_feat_dim": L.DUR_FEAT_DIM_FULL,
        "spells_enabled": True,
        "t1_split_world": True,
        "t1_node": True,
    }
    return t0, net1, trunk, t2, cfg


def _ort_session(onnx_path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    return ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])


def _assert_onnx_hygiene(onnx_path):
    L._check_onnx_no_uint8_init(onnx_path)
    m = onnx.load(onnx_path)
    ops = {n.op_type for n in m.graph.node}
    for forbidden in REX.FORBIDDEN_TRT10_OPS:
        assert forbidden not in ops, f"{os.path.basename(onnx_path)} uses forbidden TRT-10 op {forbidden}"
    REX.assert_onnx_no_uint8_shape_ops(onnx_path)
    return m


class TestGeneralingNets(unittest.TestCase):
    def test_zero_batchnorm_in_all_new_modules(self):
        torch.manual_seed(1)
        bundle = GN.GeneralingBundle()
        GN.assert_no_batchnorm(bundle, "GeneralingBundle")
        GN.assert_no_batchnorm(GN.ScaledSpellEncoder(), "ScaledSpellEncoder")

    def test_board_agg_b1_exact_zero_and_permutation_invariance(self):
        torch.manual_seed(42)
        agg = GN.BoardAgg(d_emb=GN.D_EMB, b_max=GN.B_MAX).eval()
        rng = np.random.default_rng(42)

        # (a1) B = 1 leave-one-out MUST be bit-exact +0.0 regardless of which slot 0..4 is active!
        z_rand = torch.from_numpy(rng.normal(size=(5, GN.B_MAX, GN.D_EMB)).astype(np.float32))
        masks_b1 = torch.eye(GN.B_MAX, dtype=torch.float32)  # row i has only slot i active
        with torch.no_grad():
            z_union_1, other_1 = agg.forward_with_loo(z_rand, masks_b1)
        self.assertTrue(torch.isfinite(z_union_1).all())
        self.assertGreater(float(z_union_1.abs().max()), 1e-2)
        # Bit-exact 0.0 (including checking raw int32 bit pattern == 0!)
        self.assertEqual(float(other_1.abs().max()), 0.0)
        self.assertTrue(bool((other_1.view(torch.int32) == 0).all()))

        # Empty mask (B = 0) also bit-exact +0.0 with finite zero gradients!
        z_g = z_rand[:1].clone().requires_grad_(True)
        m_zero = torch.zeros(1, GN.B_MAX, dtype=torch.float32)
        out_zero = agg(z_g, m_zero)
        self.assertTrue(bool((out_zero.view(torch.int32) == 0).all()))
        out_zero.sum().backward()
        self.assertTrue(torch.isfinite(z_g.grad).all())
        self.assertEqual(float(z_g.grad.abs().max()), 0.0)

        # (a2) Exact permutation invariance for B = 2, 3, 4, 5 (both z_union and leave-one-out other_boards!)
        for B in (2, 3, 4, 5):
            z_base = torch.from_numpy(rng.normal(size=(1, GN.B_MAX, GN.D_EMB)).astype(np.float32))
            m_base = torch.zeros(1, GN.B_MAX, dtype=torch.float32)
            m_base[0, :B] = 1.0
            with torch.no_grad():
                zu_ref, ob_ref = agg.forward_with_loo(z_base, m_base)

            # Check multiple permutations including spreading active boards into arbitrary padded slots
            perms = list(itertools.permutations(range(GN.B_MAX)))
            sample_idx = rng.choice(len(perms), size=min(24, len(perms)), replace=False)
            for pi in sample_idx:
                perm = list(perms[int(pi)])
                inv_perm = [0] * GN.B_MAX
                for new_i, old_i in enumerate(perm):
                    inv_perm[old_i] = new_i
                z_p = z_base[:, perm, :]
                m_p = m_base[:, perm]
                with torch.no_grad():
                    zu_p, ob_p = agg.forward_with_loo(z_p, m_p)
                ob_unperm = ob_p[:, inv_perm, :]
                self.assertLess(
                    float((zu_p - zu_ref).abs().max()),
                    1e-6,
                    f"BoardAgg z_union not permutation-invariant for B={B}, perm={perm}",
                )
                self.assertLess(
                    float((ob_unperm - ob_ref).abs().max()),
                    1e-6,
                    f"BoardAgg leave-one-out other_boards not permutation-equivariant for B={B}, perm={perm}",
                )

    def test_curried_ebm_strict_monotonicity_and_losses(self):
        torch.manual_seed(7)
        ebm = GN.CurriedBoardEbm(d_emb=GN.D_EMB).eval()

        # Stress test with BOTH default init AND adversarial signed weights
        for trial in range(2):
            if trial == 1:
                with torch.no_grad():
                    for p in ebm.parameters():
                        p.normal_(0.0, 0.5)

            n = 32
            z_b = torch.randn(n, GN.D_EMB)
            tech_ctx = torch.randn(n, GN.D_EMB)
            c_idx = torch.arange(n) % GN.NUM_REGIMES
            c_b = torch.nn.functional.one_hot(c_idx, num_classes=GN.NUM_REGIMES).float()
            e_base = torch.stack(
                [
                    torch.rand(n) * 1.5,  # m_b_adj / 10 >= 0
                    torch.rand(n) * 1.0,  # inc_me / 10
                    torch.rand(n) * 1.0,  # reb_opp / 10
                ],
                dim=-1,
            )

            eps = 0.05
            with torch.no_grad():
                lf_0, zn_0 = ebm(z_b, tech_ctx, e_base, c_b)
                f_0 = torch.sigmoid(lf_0)

                # 1. Increasing m_b_adj (decreasing -m_b_adj) MUST strictly increase logit_f (and F_theta)
                e_more_m = e_base.clone()
                e_more_m[:, 0] += eps
                lf_m, _ = ebm(z_b, tech_ctx, e_more_m, c_b)
                self.assertTrue(bool((lf_m > lf_0).all()), "logit_f must strictly increase with m_b_adj")
                self.assertTrue(bool((torch.sigmoid(lf_m) >= f_0).all()), "F_theta must be monotone increasing in m_b_adj")

                # 2. Increasing inc_me MUST strictly decrease logit_f (and F_theta)
                e_more_inc = e_base.clone()
                e_more_inc[:, 1] += eps
                lf_inc, _ = ebm(z_b, tech_ctx, e_more_inc, c_b)
                self.assertTrue(bool((lf_inc < lf_0).all()), "logit_f must strictly decrease with inc_me")
                self.assertTrue(bool((torch.sigmoid(lf_inc) <= f_0).all()), "F_theta must be monotone decreasing in inc_me")

                # 3. Increasing reb_opp (decreasing -reb_opp) MUST strictly increase logit_f (and F_theta)
                e_more_reb = e_base.clone()
                e_more_reb[:, 2] += eps
                lf_reb, _ = ebm(z_b, tech_ctx, e_more_reb, c_b)
                self.assertTrue(bool((lf_reb > lf_0).all()), "logit_f must strictly increase with reb_opp")
                self.assertTrue(bool((torch.sigmoid(lf_reb) >= f_0).all()), "F_theta must be monotone increasing in reb_opp")

            # Autograd exact derivative sign check everywhere
            e_req = e_base.clone().requires_grad_(True)
            lf_g, zn_g = ebm(z_b, tech_ctx, e_req, c_b)
            lf_g.sum().backward()
            self.assertTrue(bool((e_req.grad[:, 0] > 0.0).all()), "d(logit_f)/d(m_b_adj) must be strictly > 0")
            self.assertTrue(bool((e_req.grad[:, 1] < 0.0).all()), "d(logit_f)/d(inc_me) must be strictly < 0")
            self.assertTrue(bool((e_req.grad[:, 2] > 0.0).all()), "d(logit_f)/d(reb_opp) must be strictly > 0")
            self.assertEqual(tuple(zn_0.shape), (n, GN.D_EMB))

        # Non-convex discrete-cost staircase expressivity test (proves zero convex-hull mirage!):
        # Fit F($0, +1 GY) > 0.8, F($8, +3 GY) > 0.8, AND midpoint F($4, +2 GY) < 0.2 simultaneously!
        torch.manual_seed(17)
        ebm_stair = GN.CurriedBoardEbm(d_emb=GN.D_EMB).train()
        opt_s = torch.optim.Adam(ebm_stair.parameters(), lr=5e-3)
        z_st = torch.randn(1, GN.D_EMB).expand(3, -1)
        tc_st = torch.randn(1, GN.D_EMB).expand(3, -1)
        c_st = torch.tensor([[1.0, 0.0, 0.0]] * 3)
        # e_b = [m_b_adj/10, inc_me/10, reb_opp/10]: ($0, 1), ($4, 2), ($8, 3)
        e_st = torch.tensor([[0.0, 0.1, 0.0], [0.4, 0.2, 0.0], [0.8, 0.3, 0.0]])
        y_st = torch.tensor([1.0, 0.0, 1.0])
        for _ in range(250):
            opt_s.zero_grad(set_to_none=True)
            lf_st, _ = ebm_stair(z_st, tc_st, e_st, c_st)
            loss_st = torch.nn.functional.binary_cross_entropy_with_logits(lf_st, y_st)
            loss_st.backward()
            opt_s.step()
        ebm_stair.eval()
        with torch.no_grad():
            f_st = torch.sigmoid(ebm_stair(z_st, tc_st, e_st, c_st)[0])
        self.assertGreater(float(f_st[0]), 0.8, f"expected F($0, +1) > 0.8, got {f_st.tolist()}")
        self.assertLess(float(f_st[1]), 0.2, f"expected non-convex midpoint F($4, +2) < 0.2, got {f_st.tolist()}")
        self.assertGreater(float(f_st[2]), 0.8, f"expected F($8, +3) > 0.8, got {f_st.tolist()}")

        # Direct z'_b check (zero z_b + delta residual): zeroing z_in columns for z_b eliminates z_b dependence!
        ebm_direct = GN.CurriedBoardEbm(d_emb=GN.D_EMB).eval()
        with torch.no_grad():
            ebm_direct.z_in.weight[:, : GN.D_EMB].zero_()
            z1 = torch.randn(4, GN.D_EMB)
            z2 = torch.randn(4, GN.D_EMB) * 5.0
            tc = torch.randn(4, GN.D_EMB)
            eb = torch.rand(4, 3)
            cb = torch.tensor([[1.0, 0.0, 0.0]] * 4)
            _, zn1 = ebm_direct(z1, tc, eb, cb)
            _, zn2 = ebm_direct(z2, tc, eb, cb)
            self.assertEqual(float((zn1 - zn2).abs().max()), 0.0, "z'_b must have zero z_b + delta residual!")

        # Loss helpers sanity + shift invariance of gen_energy_loss
        e_raw = torch.randn(10, requires_grad=True)
        grp = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=torch.int64)
        q_t = torch.tensor([0.8, 0.5, 0.3, 0.2, 0.7, 0.4, 0.1, 0.6, 0.5, 0.2])
        vis = torch.tensor([16.0, 10.0, 8.0, 2.0, 20.0, 12.0, 6.0, 16.0, 16.0, 4.0])
        shifts = torch.tensor([13.7, -42.5, 9.1])[grp]
        l_base, r_base, v_base = GN.gen_energy_loss(e_raw, grp, q_t, vis, var_l2=5e-3, wf_min_visits=4, return_parts=True)
        l_shift, r_shift, v_shift = GN.gen_energy_loss(e_raw + shifts, grp, q_t, vis, var_l2=5e-3, wf_min_visits=4, return_parts=True)
        self.assertLess(abs(float((l_base - l_shift).detach())), 1e-6, "gen_energy_loss must be shift-invariant per group")
        self.assertLess(abs(float((r_base - r_shift).detach())), 1e-6)
        self.assertLess(abs(float((v_base - v_shift).detach())), 1e-6)
        l_base.backward()
        self.assertTrue(torch.isfinite(e_raw.grad).all())

        # VICReg, Pareto CDF, z_next, Proposal FKL losses
        zb_v = torch.randn(16, GN.D_EMB, requires_grad=True)
        vl = GN.vicreg_loss(zb_v)
        vl.backward()
        self.assertTrue(torch.isfinite(vl) and torch.isfinite(zb_v.grad).all())

        pl = GN.pareto_cdf_loss(torch.randn(8, requires_grad=True), torch.randint(0, 2, (8,)).float(), torch.full((8,), 16.0))
        zl = GN.z_next_loss(torch.randn(8, GN.D_EMB, requires_grad=True), torch.randn(8, GN.D_EMB))
        prop = GN.BoardProposalNet()
        lc, lm, li, lr_ = prop(torch.randn(8, GN.D_EMB), torch.randn(8, GN.D_EMB), torch.full((8, 1), 10.0))
        fl = GN.proposal_fkl_loss(
            lc, lm, li, lr_,
            torch.randint(0, 3, (8,)), torch.randint(0, 10, (8,)),
            torch.randint(0, 14, (8,)), torch.randint(0, 16, (8,)),
        )
        for loss_t in (pl, zl, fl):
            self.assertTrue(torch.isfinite(loss_t) and float(loss_t.detach()) > 0.0)

    def test_scaled_spell_encoder_offer_parity_and_bounded_norm(self):
        torch.manual_seed(99)
        legacy = L.SpellEncoder().eval()
        scaled = GN.ScaledSpellEncoder.from_legacy(legacy).eval()

        rng = np.random.default_rng(99)
        B = 12
        # (d1) Bit-exact 0.0 parity for offer_total in {0, 1, 2}
        for offer_total in (0, 1, 2):
            sp = np.zeros((B, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            for i in range(B):
                sp[i, 0, rng.choice(L.NUM_SPELLS, size=3, replace=True)] += 1
                sp[i, 1, rng.choice(L.NUM_SPELLS, size=2, replace=True)] += 1
                sp[i, 2, rng.choice(L.NUM_SPELLS)] += 1
                if offer_total > 0:
                    for s in rng.choice(L.NUM_SPELLS, size=offer_total, replace=False):
                        sp[i, 3, s] += 1
            sp_t = torch.from_numpy(sp)
            with torch.no_grad():
                c_leg, h_leg = legacy(sp_t)
                c_sc, h_sc = scaled(sp_t)
            self.assertEqual(
                float((c_sc - c_leg).abs().max()),
                0.0,
                f"ScaledSpellEncoder must be bit-exact at offer_total={offer_total}",
            )
            self.assertEqual(
                float((h_sc - h_leg).abs().max()),
                0.0,
                f"ScaledSpellEncoder spell_h must be bit-exact at offer_total={offer_total}",
            )

        # (d2) Bounded channel-3 bmm norm at offer_total == 8 (and 24) vs 4x/12x blowup in legacy!
        sp2 = torch.zeros(1, L.SPELL_CHANNELS, L.NUM_SPELLS, dtype=torch.uint8)
        sp2[0, 3, 0] = 2  # same spell repeated twice -> clean norm reference
        sp8 = torch.zeros(1, L.SPELL_CHANNELS, L.NUM_SPELLS, dtype=torch.uint8)
        sp8[0, 3, 0] = 8  # 4x offer_total
        sp24 = torch.zeros(1, L.SPELL_CHANNELS, L.NUM_SPELLS, dtype=torch.uint8)
        sp24[0, 3, 0] = 24  # 12x offer_total

        with torch.no_grad():
            # Measure exact pre-ctx_proj pooled channel-3 bucket norm
            def _ch3_pool_norm(enc, sp_u8):
                sp_f = sp_u8.float()
                if isinstance(enc, GN.ScaledSpellEncoder):
                    ot = sp_f[:, 3:4, :].sum(dim=2, keepdim=True)
                    os_ = 2.0 / torch.clamp_min(ot, 2.0)
                    one = os_ * 0.0 + 1.0
                    sp_norm = sp_f * (enc.cnt_scale * torch.cat([one, one, one, os_], dim=1))
                else:
                    sp_norm = sp_f * enc.cnt_scale
                _, sh = enc(sp_u8)
                pooled_ch3 = torch.bmm(sp_norm[:, 3:4, :], sh).reshape(-1)
                return float(pooled_ch3.norm())

            leg_n2 = _ch3_pool_norm(legacy, sp2)
            leg_n8 = _ch3_pool_norm(legacy, sp8)
            sc_n2 = _ch3_pool_norm(scaled, sp2)
            sc_n8 = _ch3_pool_norm(scaled, sp8)
            sc_n24 = _ch3_pool_norm(scaled, sp24)

        self.assertAlmostEqual(sc_n2, leg_n2, places=6)
        self.assertAlmostEqual(sc_n8, sc_n2, places=5, msg="ScaledSpellEncoder ch3 norm must stay invariant at offer_total=8")
        self.assertAlmostEqual(sc_n24, sc_n2, places=5, msg="ScaledSpellEncoder ch3 norm must stay invariant at offer_total=24")
        self.assertGreater(leg_n8 / max(leg_n2, 1e-6), 3.0, "legacy encoder should exhibit ~4x blowup at offer_total=8")

    def test_all_6_onnx_graphs_exact_parity_and_mixed_context_shared_trunk(self):
        t0, net1, trunk, t2, cfg = _build_tiny_spell_models(seed=2026)
        torch.manual_seed(2026)
        bundle = GN.GeneralingBundle(ch_t2=t2.ch, trunk_ch=net1.ch, spell_enc_init=t2.spell_enc).eval()
        # Give post_film non-zero weights on BOTH global_scal (0..8) AND asymmetric ctx_128 columns
        # (other_boards_b 8..72 vs techline_ctx 72..136) so any column swap is caught immediately!
        with torch.no_grad():
            bundle.post_film.fc1.weight[:, GN.GLOBAL_SCAL_DIM : GN.GLOBAL_SCAL_DIM + GN.D_EMB].normal_(0.0, 0.12)
            bundle.post_film.fc1.weight[:, GN.GLOBAL_SCAL_DIM + GN.D_EMB :].normal_(0.0, 0.25)
            bundle.post_film.film_proj.weight.normal_(0.0, 0.15)
            bundle.post_film.film_proj.bias.normal_(0.0, 0.05)

        rng = np.random.default_rng(2026)
        u, b = 3, 8
        case = UG._build_synthetic_verify_batch(rng, cfg, u=u, b=b, seed_offer_total=5)
        # Ensure mixed-context shared trunk: hidx = [0, 1, 2, 0, 1, 2, 0, 1] -> >= 2 rows per trunk!
        for tr_i in range(u):
            self.assertGreaterEqual(int((case["hidx"] == tr_i).sum()), 2)

        f_w = L.fold_t2_arb_weights(t2)
        fold_t0 = L.T0ExportFolded(t0, t2, folded=f_w, fp16_out=False, per_side_necro=True).eval()
        with torch.no_grad():
            t0c, t0s, rf48, rr48, rtbl_p, rsfc, rstb = fold_t0(
                torch.from_numpy(case["rs"]), torch.from_numpy(case["rnecro"])
            )
            ut0_f32 = L.pack_ut0_tensors(rf48, rr48, rtbl_p, rsfc, rstb)

        # Mixed-money + mixed-ctx_128: rows 0..3 have ctx_128 = 0 (non-generaling),
        # rows 4..7 have nonzero [other_boards_b (0..64), techline_ctx (64..128)].
        gscal_mixed_np = rng.uniform(0.0, 1.5, size=(b, GN.GLOBAL_SCAL_DIM)).astype(np.float32)
        gscal_mixed_t = torch.from_numpy(gscal_mixed_np)
        ctx_mixed_np = rng.uniform(-0.8, 0.8, size=(b, GN.GEN_CTX_DIM)).astype(np.float32)
        ctx_mixed_np[: b // 2] = 0.0
        ctx_mixed_t = torch.from_numpy(ctx_mixed_np)
        with torch.no_grad():
            film_mixed_t = bundle.post_film(
                gscal_mixed_t, ctx_mixed_t[:, : GN.D_EMB], ctx_mixed_t[:, GN.D_EMB :]
            )

        # 1. Pure FP32 ONNX export of ALL 6 graphs -> strict max_abs_diff < 1e-6 vs PyTorch!
        with tempfile.TemporaryDirectory(prefix="gen_onnx_f32_") as td:
            board_mods = GN.export_split_global_board_onnx(
                trunk, t2, td, post_film=bundle.post_film, dev="cpu", pos_value=False, folded=f_w, fp16_io=False
            )
            gen_mod = GN.export_gen_core_onnx(bundle, os.path.join(td, "gen_core.onnx"), dev="cpu", fp16_io=False)
            ebm_mod = GN.export_board_ebm_onnx(bundle, os.path.join(td, "board_ebm.onnx"), dev="cpu", fp16_io=False)

            all_6 = (
                "tier1_board.onnx",
                "tier1_world_head.onnx",
                "tier2.onnx",
                "tier2_energy.onnx",
                "gen_core.onnx",
                "board_ebm.onnx",
            )
            for fn in all_6:
                _assert_onnx_hygiene(os.path.join(td, fn))

            # (1) tier1_board.onnx: PyTorch vs ORT CPU + full money/global rscal canonicalization invariance!
            # Construct two inputs with identical board_nw_diff but completely different money (r0, r1, r5 = board_nw + 0.5*(r0-r1))
            # and global scores/turns: tier1_board MUST strip 0.5*(r0-r1) in-graph and emit bit-identical outputs!
            s_t1b = _ort_session(os.path.join(td, "tier1_board.onnx"))
            rscal_mu_exact = case["rscal_mu"].copy()
            rscal_mu_exact[:, 5] = np.array([0.25, -0.50, 0.75], dtype=np.float32)
            rscal_money_a = rscal_mu_exact.copy()
            rscal_money_b = rscal_mu_exact.copy()
            rscal_money_a[:, 0] = np.array([0.25, 1.50, 0.75], dtype=np.float32)
            rscal_money_a[:, 1] = np.array([1.25, 0.25, 0.00], dtype=np.float32)
            rscal_money_a[:, 5] = rscal_mu_exact[:, 5] + 0.5 * (rscal_money_a[:, 0] - rscal_money_a[:, 1])
            rscal_money_b[:, 0] = np.array([1.75, 0.00, 1.50], dtype=np.float32)
            rscal_money_b[:, 1] = np.array([0.00, 1.25, 1.00], dtype=np.float32)
            rscal_money_b[:, 5] = rscal_mu_exact[:, 5] + 0.5 * (rscal_money_b[:, 0] - rscal_money_b[:, 1])
            for idx in GN.GLOBAL_RSCAL_IDX[2:]:
                rscal_money_a[:, idx] = rng.uniform(-1.0, 2.0, size=(u,)).astype(np.float32)
                rscal_money_b[:, idx] = rng.uniform(-1.0, 2.0, size=(u,)).astype(np.float32)

            t1b_feed = {
                "rboard": case["rboard"],
                "rterr": case["rterr"],
                "rscal": rscal_money_a,
                "rreinf": case["rreinf"],
                "rtbl": case["rtbl"],
                "rt0_ctx": t0c.numpy(),
                "rnecro": case["rnecro"],
                "rdur": case["rdur"],
            }
            yh_o, rbl_o, pool_o = s_t1b.run(None, t1b_feed)
            yh_o_b, rbl_o_b, pool_o_b = s_t1b.run(None, t1b_feed | {"rscal": rscal_money_b})
            with torch.no_grad():
                yh_p, rbl_p, pool_p = board_mods["tier1_board"](
                    torch.from_numpy(case["rboard"]),
                    torch.from_numpy(case["rterr"]),
                    torch.from_numpy(rscal_money_a),
                    torch.from_numpy(case["rreinf"]),
                    torch.from_numpy(case["rtbl"]),
                    t0c,
                    torch.from_numpy(case["rnecro"]),
                    torch.from_numpy(case["rdur"]),
                )
                yh_p_mu, rbl_p_mu, pool_p_mu = board_mods["tier1_board"](
                    torch.from_numpy(case["rboard"]),
                    torch.from_numpy(case["rterr"]),
                    torch.from_numpy(rscal_mu_exact),
                    torch.from_numpy(case["rreinf"]),
                    torch.from_numpy(case["rtbl"]),
                    t0c,
                    torch.from_numpy(case["rnecro"]),
                    torch.from_numpy(case["rdur"]),
                )
                # Verify exact linear split identity: r_bias_local + w_scal_global @ global_scal == r_bias_pub
                # across arbitrary consistent (money_me, money_opp, nw_diff)!
                orig_t1b = L.Tier1BoardExportArbFolded(trunk, t2, folded=f_w, fp16_out=False).eval()
                _, rb_pub_a = orig_t1b(
                    torch.from_numpy(case["rboard"]),
                    torch.from_numpy(case["rterr"]),
                    torch.from_numpy(rscal_money_a),
                    torch.from_numpy(case["rreinf"]),
                    torch.from_numpy(case["rtbl"]),
                    t0c,
                    torch.from_numpy(case["rnecro"]),
                    torch.from_numpy(case["rdur"]),
                )
                w_glob = GN.extract_w_scal_global(t2, folded=f_w, include_nw_money_split=True)
                rb_recon_a = rbl_p + torch.nn.functional.linear(
                    GN.extract_global_scal(torch.from_numpy(rscal_money_a)), w_glob
                )
            self.assertLess(float((rb_recon_a - rb_pub_a).abs().max()), 1e-6)
            # Money-only variation (r0, r1, r5 consistently) produces bit-identical tier1_board outputs!
            self.assertEqual(float(np.max(np.abs(yh_o - yh_o_b))), 0.0)
            self.assertEqual(float(np.max(np.abs(rbl_o - rbl_o_b))), 0.0)
            self.assertEqual(float(np.max(np.abs(pool_o - pool_o_b))), 0.0)
            self.assertEqual(float((yh_p - yh_p_mu).abs().max()), 0.0)
            self.assertEqual(float((rbl_p - rbl_p_mu).abs().max()), 0.0)
            self.assertEqual(float((pool_p - pool_p_mu).abs().max()), 0.0)
            self.assertLess(float(np.max(np.abs(yh_o - yh_p.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(rbl_o - rbl_p.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(pool_o - pool_p.numpy()))), 1e-6)
            # Also test realistic non-dyadic integer-dollar /10.0 and /20.0 money (lview.rs:1726-1731):
            # B = 3 board_nw_diff, money = [0, 0] vs [17, 4] (1-ULP f32 rounding -> < 1e-6 output invariance!)
            rscal_nd_a = case["rscal_mu"].copy()
            rscal_nd_b = case["rscal_mu"].copy()
            rscal_nd_a[:, 0] = 0.0 / 10.0
            rscal_nd_a[:, 1] = 0.0 / 10.0
            rscal_nd_a[:, 5] = (3.0 + 0.0 - 0.0) / 20.0
            rscal_nd_b[:, 0] = 17.0 / 10.0
            rscal_nd_b[:, 1] = 4.0 / 10.0
            rscal_nd_b[:, 5] = (3.0 + 17.0 - 4.0) / 20.0
            yh_nd_a, rbl_nd_a, pool_nd_a = s_t1b.run(None, t1b_feed | {"rscal": rscal_nd_a})
            yh_nd_b, rbl_nd_b, pool_nd_b = s_t1b.run(None, t1b_feed | {"rscal": rscal_nd_b})
            self.assertLess(float(np.max(np.abs(yh_nd_a - yh_nd_b))), 1e-6)
            self.assertLess(float(np.max(np.abs(rbl_nd_a - rbl_nd_b))), 1e-6)
            self.assertLess(float(np.max(np.abs(pool_nd_a - pool_nd_b))), 1e-6)

            # Also update case["rscal_mu"] to rscal_mu_exact so downstream SplitGlobalT2Adapter matches yh_o!
            case["rscal_mu"] = rscal_mu_exact

            # (2) tier1_world_head.onnx (mixed-money + mixed-ctx_128 shared-trunk with in-graph PostCacheFiLM!)
            s_t1w = _ort_session(os.path.join(td, "tier1_world_head.onnx"))
            v1_o = s_t1w.run(
                None,
                {
                    "h_pub": yh_o,
                    "r_bias_local": rbl_o,
                    "pub_idx": case["hidx"],
                    "rspell": case["rspell"],
                    "global_scal": gscal_mixed_np,
                    "ctx_128": ctx_mixed_np,
                },
            )[0]
            with torch.no_grad():
                v1_p = board_mods["tier1_world_head"](
                    yh_p,
                    rbl_p,
                    torch.from_numpy(case["hidx"]),
                    torch.from_numpy(case["rspell"]),
                    gscal_mixed_t,
                    ctx_mixed_t,
                )
            self.assertLess(float(np.max(np.abs(v1_o - v1_p.numpy()))), 1e-6)

            # Verify exact column order [other_boards_b (0..64), techline_ctx (64..128)] (swapping MUST fail!)
            ctx_swapped_np = np.concatenate([ctx_mixed_np[:, GN.D_EMB :], ctx_mixed_np[:, : GN.D_EMB]], axis=1)
            v1_swap = s_t1w.run(
                None,
                {
                    "h_pub": yh_o,
                    "r_bias_local": rbl_o,
                    "pub_idx": case["hidx"],
                    "rspell": case["rspell"],
                    "global_scal": gscal_mixed_np,
                    "ctx_128": ctx_swapped_np,
                },
            )[0]
            self.assertGreater(float(np.max(np.abs(v1_swap[b // 2 :] - v1_o[b // 2 :]))), 1e-4)

            # (3) tier2.onnx & (4) tier2_energy.onnx (mixed-money + mixed-ctx_128 shared-trunk!)
            s_t2 = _ort_session(os.path.join(td, "tier2.onnx"))
            s_t2e = _ort_session(os.path.join(td, "tier2_energy.onnx"))
            t2_feed = {
                "yh_base": yh_o,
                "ut0_pack": ut0_f32.numpy(),
                "hidx": case["hidx"],
                "nfinal": case["nfinal"].astype(np.uint8),
                "nflags": case["nflags"].astype(np.uint8),
                "nreinf": case["nreinf"].astype(np.uint8),
                "nscal": case["nscal"],
                "nspell": case["nspell"],
                "ndur": case["ndur"],
                "global_scal": gscal_mixed_np,
                "ctx_128": ctx_mixed_np,
            }
            v2_o, klv_o = s_t2.run(None, t2_feed | {"k_pack": case["k_pack"]})
            v2e_o, en_o = s_t2e.run(None, t2_feed)
            with torch.no_grad():
                nf_u8 = torch.from_numpy(case["nfinal"].astype(np.uint8))
                nfl_u8 = torch.from_numpy(case["nflags"].astype(np.uint8))
                nr_u8 = torch.from_numpy(case["nreinf"].astype(np.uint8))
                v2_p, klv_p = board_mods["tier2"](
                    yh_p, ut0_f32, torch.from_numpy(case["hidx"]), nf_u8, nfl_u8, nr_u8,
                    torch.from_numpy(case["nscal"]), torch.from_numpy(case["nspell"]),
                    torch.from_numpy(case["ndur"]), gscal_mixed_t, ctx_mixed_t, torch.from_numpy(case["k_pack"]),
                )
                v2e_p, en_p = board_mods["tier2_energy"](
                    yh_p, ut0_f32, torch.from_numpy(case["hidx"]), nf_u8, nfl_u8, nr_u8,
                    torch.from_numpy(case["nscal"]), torch.from_numpy(case["nspell"]),
                    torch.from_numpy(case["ndur"]), gscal_mixed_t, ctx_mixed_t,
                )
            self.assertLess(float(np.max(np.abs(v2_o - v2_p.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(klv_o - klv_p.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(v2e_o - v2e_p.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(en_o - en_p.numpy()))), 1e-6)

            # Explicit mixed-money shared-trunk test with ctx_128 = 0 (non-generaling mode!):
            # Two identical-node rows sharing hidx=0 with different money/scores MUST produce distinct
            # outputs via in-graph PostCacheFiLM(global_scal, 0, 0) AND match PyTorch to < 1e-6!
            mm_hidx = np.array([0, 0, 0], dtype=np.int32)
            mm_gscal = np.array(
                [
                    [1.7, 0.4, 15.0 / 30.0, 2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0, 0.0],
                    [0.2, 1.4, 25.0 / 30.0, 1.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0, 0.0, 1.0],
                    [0.8, 0.8, 10.0 / 30.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )
            mm_ctx = np.zeros((3, GN.GEN_CTX_DIM), dtype=np.float32)
            mm_ctx[2] = rng.uniform(-0.7, 0.7, size=(GN.GEN_CTX_DIM,)).astype(np.float32)  # row 2 nonzero ctx
            mm_rspell = np.repeat(case["rspell"][0:1], 3, axis=0)
            mm_nfinal = np.repeat(case["nfinal"][0:1], 3, axis=0)
            mm_nflags = np.repeat(case["nflags"][0:1], 3, axis=0)
            mm_nreinf = np.repeat(case["nreinf"][0:1], 3, axis=0)
            mm_nscal = np.repeat(case["nscal"][0:1], 3, axis=0)
            mm_nspell = np.repeat(case["nspell"][0:1], 3, axis=0)
            mm_ndur = np.repeat(case["ndur"][0:1], 3, axis=0)
            mm_kids = np.array([r * SL.CELLS * cfg["lv_slots"] + 7 * cfg["lv_slots"] + s for r in range(3) for s in (0, 1, 10, 40)], dtype=np.int32)
            mm_kpack = L.pack_arb_compact_kids(mm_kids, lv_slots=cfg["lv_slots"])

            mm_v1_o = s_t1w.run(
                None,
                {
                    "h_pub": yh_o, "r_bias_local": rbl_o, "pub_idx": mm_hidx,
                    "rspell": mm_rspell, "global_scal": mm_gscal, "ctx_128": mm_ctx,
                },
            )[0]
            mm_t2_feed = {
                "yh_base": yh_o, "ut0_pack": ut0_f32.numpy(), "hidx": mm_hidx,
                "nfinal": mm_nfinal.astype(np.uint8), "nflags": mm_nflags.astype(np.uint8),
                "nreinf": mm_nreinf.astype(np.uint8), "nscal": mm_nscal, "nspell": mm_nspell,
                "ndur": mm_ndur, "global_scal": mm_gscal, "ctx_128": mm_ctx,
            }
            mm_v2_o, mm_klv_o = s_t2.run(None, mm_t2_feed | {"k_pack": mm_kpack})
            mm_v2e_o, mm_en_o = s_t2e.run(None, mm_t2_feed)
            # Row 0 vs Row 1 both have ctx_128 = 0 and identical board/node, differing ONLY in global_scal!
            self.assertGreater(abs(float(mm_v1_o[0] - mm_v1_o[1])), 1e-4)
            self.assertGreater(abs(float(mm_v2_o[0] - mm_v2_o[1])), 1e-4)
            self.assertGreater(abs(float(mm_en_o[0] - mm_en_o[1])), 1e-4)
            self.assertGreater(float(np.max(np.abs(mm_klv_o[:4, 0] - mm_klv_o[4:8, 0]))), 1e-4)
            # Row 2 vs Row 0 also differs with nonzero ctx_128!
            self.assertGreater(abs(float(mm_v2_o[2] - mm_v2_o[0])), 1e-4)

            # Also verify Python SplitGlobalT2Adapter (wrapping unmodified T2NetArb) vs ORT CPU (< 1e-6!)
            adapter = GN.SplitGlobalT2Adapter(t2).eval()
            with torch.no_grad():
                h_tr, base_p, reinf_st = trunk.forward_trunk_with_base(
                    torch.from_numpy(case["rboard"]),
                    torch.from_numpy(case["rterr"]),
                    torch.from_numpy(case["rscal_mu"]),
                    torch.from_numpy(case["rreinf"]),
                    torch.from_numpy(case["rtbl"]),
                    t0c,
                    rnecro=torch.from_numpy(case["rnecro"]),
                    rdur=torch.from_numpy(case["rdur"]),
                )
                v1_ad = adapter.forward_root(
                    h_tr, base_p, reinf_st, torch.from_numpy(case["rscal_mu"]),
                    torch.from_numpy(case["rreinf"]), t0c, torch.from_numpy(case["hidx"]),
                    torch.from_numpy(case["rspell"]), gscal_mixed_t, film_mixed_t,
                    rdur=torch.from_numpy(case["rdur"]), pos_value=False,
                )
                v2_ad, klg_ad, kvl_ad, en_ad = adapter.forward_t2(
                    h_tr, base_p, t0c, t0s, torch.from_numpy(case["rtbl"]),
                    torch.from_numpy(case["hidx"]), torch.from_numpy(case["nfinal"]),
                    torch.from_numpy(case["nflags"]), torch.from_numpy(case["nreinf"]),
                    torch.from_numpy(case["nscal"]), film_mixed_t, torch.from_numpy(case["kid"]),
                    rnecro=torch.from_numpy(case["rnecro"]), rdur=torch.from_numpy(case["rdur"]),
                    ndur=torch.from_numpy(case["ndur"]), nspell=torch.from_numpy(case["nspell"]),
                )
                mm_gscal_t = torch.from_numpy(mm_gscal)
                mm_ctx_t = torch.from_numpy(mm_ctx)
                mm_film_t = bundle.post_film(mm_gscal_t, mm_ctx_t[:, : GN.D_EMB], mm_ctx_t[:, GN.D_EMB :])
                mm_v1_ad = adapter.forward_root(
                    h_tr, base_p, reinf_st, torch.from_numpy(case["rscal_mu"]),
                    torch.from_numpy(case["rreinf"]), t0c, torch.from_numpy(mm_hidx),
                    torch.from_numpy(mm_rspell), mm_gscal_t, mm_film_t,
                    rdur=torch.from_numpy(case["rdur"]), pos_value=False,
                )
                mm_v2_ad, mm_klg_ad, mm_kvl_ad, mm_en_ad = adapter.forward_t2(
                    h_tr, base_p, t0c, t0s, torch.from_numpy(case["rtbl"]),
                    torch.from_numpy(mm_hidx), torch.from_numpy(mm_nfinal),
                    torch.from_numpy(mm_nflags), torch.from_numpy(mm_nreinf),
                    torch.from_numpy(mm_nscal), mm_film_t, torch.from_numpy(mm_kids),
                    rnecro=torch.from_numpy(case["rnecro"]), rdur=torch.from_numpy(case["rdur"]),
                    ndur=torch.from_numpy(mm_ndur), nspell=torch.from_numpy(mm_nspell),
                )
            self.assertLess(float(np.max(np.abs(v1_o - v1_ad.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(v2_o - v2_ad.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(klv_o[:, 0] - klg_ad.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(klv_o[:, 1] - kvl_ad.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(en_o - en_ad.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(mm_v1_o - mm_v1_ad.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(mm_v2_o - mm_v2_ad.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(mm_klv_o[:, 0] - mm_klg_ad.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(mm_klv_o[:, 1] - mm_kvl_ad.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(mm_v2e_o - mm_v2_ad.numpy()))), 1e-6)
            self.assertLess(float(np.max(np.abs(mm_en_o - mm_en_ad.numpy()))), 1e-6)

            # (5) gen_core.onnx: PyTorch vs ORT CPU (< 1e-6 on all 8 outputs!)
            s_gen = _ort_session(os.path.join(td, "gen_core.onnx"))
            g_n, m_n = 3, 9
            gen_feed = {
                "tech_slots": rng.uniform(0.0, 1.0, size=(g_n, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float32),
                "gen_scal": rng.uniform(0.0, 1.0, size=(g_n, GN.GEN_SCAL_DIM)).astype(np.float32),
                "pool_h128": rng.uniform(0.0, 1.0, size=(g_n, GN.B_MAX, 256)).astype(np.float32),
                "hand_b": rng.integers(0, 4, size=(g_n, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8),
                "board_mask": np.array(
                    [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=np.float32
                ),
                "global_scal": rng.uniform(0.0, 1.0, size=(g_n, GN.GLOBAL_SCAL_DIM)).astype(np.float32),
                "grp": np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int32),
                "cand_delta": rng.uniform(-0.5, 0.5, size=(m_n, GN.CAND_DELTA_DIM)).astype(np.float32),
                "z_override": np.zeros((g_n, GN.B_MAX, GN.D_EMB), dtype=np.float32),
                "use_z_override": np.zeros((g_n, GN.B_MAX, 1), dtype=np.float32),
            }
            gen_o = s_gen.run(None, gen_feed)
            with torch.no_grad():
                gen_p = gen_mod(*(torch.from_numpy(gen_feed[k]) for k in (
                    "tech_slots", "gen_scal", "pool_h128", "hand_b", "board_mask",
                    "global_scal", "grp", "cand_delta", "z_override", "use_z_override",
                )))
            for oi, (o_np, p_t) in enumerate(zip(gen_o, gen_p)):
                p_np = p_t.numpy()
                diff = np.abs(o_np - p_np)
                scale = max(1.0, float(np.max(np.abs(p_np))))
                self.assertLess(
                    float(np.max(diff)),
                    1e-6 * scale,
                    f"gen_core.onnx output #{oi} exceeded scaled 1e-6 diff (scale={scale:.2f})",
                )
                self.assertLess(
                    float(np.mean(diff)),
                    5e-7 * scale,
                    f"gen_core.onnx output #{oi} mean_diff >= 5e-7 * scale",
                )
            # B=1 row 0 leave-one-out other_boards bit-exact 0.0 inside ONNX Runtime too!
            self.assertEqual(float(np.max(np.abs(gen_o[3][0]))), 0.0)

            # (6) board_ebm.onnx: PyTorch vs ORT CPU (< 1e-6 on all 7 outputs!)
            s_ebm = _ort_session(os.path.join(td, "board_ebm.onnx"))
            np_, ne_ = 4, 7
            c_oh = np.eye(GN.NUM_REGIMES, dtype=np.float32)[np.arange(ne_) % GN.NUM_REGIMES]
            ebm_feed = {
                "z_b_prop": rng.uniform(-1.0, 1.0, size=(np_, GN.D_EMB)).astype(np.float32),
                "tech_ctx_prop": rng.uniform(-1.0, 1.0, size=(np_, GN.D_EMB)).astype(np.float32),
                "m_eff_rem": rng.uniform(0.0, 20.0, size=(np_, 1)).astype(np.float32),
                "z_b_eval": rng.uniform(-1.0, 1.0, size=(ne_, GN.D_EMB)).astype(np.float32),
                "tech_ctx_eval": rng.uniform(-1.0, 1.0, size=(ne_, GN.D_EMB)).astype(np.float32),
                "e_b": rng.uniform(0.0, 1.5, size=(ne_, 3)).astype(np.float32),
                "c_b": c_oh,
            }
            ebm_o = s_ebm.run(None, ebm_feed)
            with torch.no_grad():
                ebm_p = ebm_mod(*(torch.from_numpy(ebm_feed[k]) for k in (
                    "z_b_prop", "tech_ctx_prop", "m_eff_rem", "z_b_eval", "tech_ctx_eval", "e_b", "c_b"
                )))
            for oi, (o_np, p_t) in enumerate(zip(ebm_o, ebm_p)):
                p_np = p_t.numpy()
                diff = np.abs(o_np - p_np)
                scale = max(1.0, float(np.max(np.abs(p_np))))
                self.assertLess(
                    float(np.max(diff)),
                    1e-6 * scale,
                    f"board_ebm.onnx output #{oi} exceeded scaled 1e-6 diff (scale={scale:.2f})",
                )
                self.assertLess(
                    float(np.mean(diff)),
                    5e-7 * scale,
                    f"board_ebm.onnx output #{oi} mean_diff >= 5e-7 * scale",
                )

        # 2. Production FP16-IO ONNX export of ALL 6 graphs: verify f16/f32 I/O contract & hygiene!
        with tempfile.TemporaryDirectory(prefix="gen_onnx_f16_") as td16:
            GN.export_split_global_board_onnx(
                trunk, t2, td16, post_film=bundle.post_film, dev="cpu", pos_value=False, folded=f_w, fp16_io=True
            )
            GN.export_gen_core_onnx(bundle, os.path.join(td16, "gen_core.onnx"), dev="cpu", fp16_io=True)
            GN.export_board_ebm_onnx(bundle, os.path.join(td16, "board_ebm.onnx"), dev="cpu", fp16_io=True)
            for fn in ("tier1_board.onnx", "tier1_world_head.onnx", "tier2.onnx", "tier2_energy.onnx", "gen_core.onnx", "board_ebm.onnx"):
                m = _assert_onnx_hygiene(os.path.join(td16, fn))
                if fn in ("tier1_world_head.onnx", "tier2.onnx", "tier2_energy.onnx"):
                    inp_dt = {vi.name: vi.type.tensor_type.elem_type for vi in m.graph.input}
                    inp_dim1 = {
                        vi.name: vi.type.tensor_type.shape.dim[1].dim_value
                        for vi in m.graph.input
                        if len(vi.type.tensor_type.shape.dim) >= 2
                    }
                    self.assertNotIn("film_gb", inp_dt, f"{fn} must not take legacy film_gb input")
                    self.assertEqual(
                        inp_dt["global_scal"],
                        onnx.TensorProto.FLOAT,
                        f"{fn} global_scal must be f32",
                    )
                    self.assertEqual(inp_dim1["global_scal"], GN.GLOBAL_SCAL_DIM)
                    self.assertEqual(
                        inp_dt["ctx_128"],
                        onnx.TensorProto.FLOAT16,
                        f"{fn} ctx_128 must be f16 in production fp16_io=True export",
                    )
                    self.assertEqual(inp_dim1["ctx_128"], GN.GEN_CTX_DIM)
                    if fn == "tier1_world_head.onnx":
                        init_names = {t.name for t in m.graph.initializer}
                        self.assertIn(
                            "w_scal_global_t",
                            init_names,
                            "tier1_world_head.onnx must embed w_scal_global_t initializer",
                        )
                elif fn == "gen_core.onnx":
                    out_dt = {vi.name: vi.type.tensor_type.elem_type for vi in m.graph.output}
                    self.assertEqual(out_dt["other_boards"], onnx.TensorProto.FLOAT16)
                    self.assertEqual(out_dt["techline_ctx"], onnx.TensorProto.FLOAT16)
                    self.assertEqual(out_dt["film_gb"], onnx.TensorProto.FLOAT16)

    def test_nonlinear_film_live_grads_and_mlg_generaling_train(self):
        # 1. Nonlinear 2-layer PostCacheFiLM: exact 0.0 at step 0, O(1) step-1 grad on fc1 & film_proj
        torch.manual_seed(11)
        pf = GN.PostCacheFiLM()
        g = torch.randn(4, GN.GLOBAL_SCAL_DIM)
        ob = torch.randn(4, GN.D_EMB)
        tc = torch.randn(4, GN.D_EMB)
        out0 = pf(g, ob, tc)
        self.assertEqual(float(out0.detach().abs().max()), 0.0)
        (out0 - 0.5).pow(2).mean().backward()
        self.assertGreater(float(pf.film_proj.weight.grad.abs().max()), 1e-4)

        # 2. Live-parameter SplitGlobalT2Adapter flows gradients directly into t2.spell_enc
        t0, net1, trunk, t2, cfg = _build_tiny_spell_models(seed=33)
        t2.train()
        for m in t2.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                m.eval()
        adapter = GN.SplitGlobalT2Adapter(t2)
        rng = np.random.default_rng(33)
        case = UG._build_synthetic_verify_batch(rng, cfg, u=2, b=4, seed_offer_total=2)
        t0c, t0s = t0(torch.from_numpy(case["rs"]))
        h_tr, bp, rs = trunk.forward_trunk_with_base(
            torch.from_numpy(case["rboard"]),
            torch.from_numpy(case["rterr"]),
            torch.from_numpy(case["rscal_mu"]),
            torch.from_numpy(case["rreinf"]),
            torch.from_numpy(case["rtbl"]),
            t0c,
            rnecro=torch.from_numpy(case["rnecro"]),
            rdur=torch.from_numpy(case["rdur"]),
        )
        gscal = torch.randn(4, GN.GLOBAL_SCAL_DIM)
        fgb = torch.randn(4, 2 * t2.ch) * 0.1
        v1_l = adapter.forward_root_logits(
            h_tr, bp, rs, torch.from_numpy(case["rscal_mu"]), torch.from_numpy(case["rreinf"]),
            t0c, torch.from_numpy(case["hidx"]), torch.from_numpy(case["rspell"]), gscal, fgb,
            rdur=torch.from_numpy(case["rdur"]), pos_value=False,
        )
        t2.zero_grad(set_to_none=True)
        v1_l.pow(2).mean().backward()
        self.assertIsNotNone(t2.spell_enc.in_proj.weight.grad)
        self.assertGreater(float(t2.spell_enc.in_proj.weight.grad.abs().max()), 0.0)

        # 3. MLG1/MLG2/MLBD binary chunk roundtrip + game_id-disjoint holdout + run_generaling_train smoke test
        gids = np.repeat(np.arange(1, 41, dtype=np.uint64), 3)
        ho_m = GN.game_id_holdout_mask(gids, holdout_every=5)
        # Every game_id must be 100% in train OR 100% in holdout (zero leakage!)
        self.assertEqual(len(set(gids[ho_m].tolist()) & set(gids[~ho_m].tolist())), 0)
        self.assertTrue(bool(ho_m.any()) and bool((~ho_m).any()))

        with tempfile.TemporaryDirectory(prefix="mlg_smoke_") as td:
            data_dir = os.path.join(td, "data_g1")
            out_dir = os.path.join(td, "out_g1")
            r1 = np.zeros(12, dtype=GN.MLG1_DTYPE)
            r1["game_id"] = np.arange(1, 13, dtype=np.uint64)
            r1["num_boards"] = 2
            r1["visits"] = 32
            r1["search_q"] = rng.uniform(0.2, 0.8, size=12).astype(np.float32)
            r1["outcome"] = rng.choice([0.0, 1.0], size=12).astype(np.float32)
            r1["t1_world_v"] = r1["search_q"]
            r1["tech_slots"] = rng.uniform(0.0, 1.0, size=(12, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float32)
            r1["gen_scal"] = rng.uniform(0.0, 1.0, size=(12, GN.GEN_SCAL_DIM)).astype(np.float32)
            r1["board_mask"][:, :2] = 1.0
            r1["pool_h128"] = rng.uniform(0.0, 1.0, size=(12, GN.B_MAX, 256)).astype(np.float32)
            r1["hand_b"] = rng.integers(0, 3, size=(12, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(data_dir, "gen_t1", "chunk_0000.bin"), GN.MLG1_MAGIC, r1)

            r2 = np.zeros(24, dtype=GN.MLG2_DTYPE)
            r2["game_id"] = np.repeat(np.arange(1, 9, dtype=np.uint64), 3)
            r2["root_id"] = np.repeat(np.arange(8, dtype=np.uint32), 3)
            r2["visits"] = 12
            r2["multi_ply_q"] = rng.uniform(0.2, 0.8, size=24).astype(np.float32)
            r2["cand_delta"] = rng.uniform(-0.5, 0.5, size=(24, GN.CAND_DELTA_DIM)).astype(np.float32)
            GN.write_gen_chunk(os.path.join(data_dir, "gen_t2", "chunk_0000.bin"), GN.MLG2_MAGIC, r2)

            rb = np.zeros(16, dtype=GN.MLBD_DTYPE)
            rb["game_id"] = np.repeat(np.arange(1, 9, dtype=np.uint64), 2)
            rb["regime_c"] = rng.integers(0, 3, size=16, dtype=np.uint8)
            rb["is_pos"] = np.tile([1, 0], 8).astype(np.uint8)
            rb["visits"] = 20
            rb["m_b_adj"] = rng.integers(0, 10, size=16, dtype=np.uint16)
            rb["inc_me"] = rng.integers(0, 8, size=16, dtype=np.uint16)
            rb["reb_opp"] = rng.integers(0, 6, size=16, dtype=np.uint16)
            rb["m_eff_rem"] = 12
            rb["q_sink"] = 0.5
            rb["pool_h128"] = rng.uniform(0.0, 1.0, size=(16, 256)).astype(np.float32)
            rb["hand_b"] = rng.integers(0, 3, size=(16, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            rb["tech_ctx"] = rng.uniform(-1.0, 1.0, size=(16, GN.D_EMB)).astype(np.float32)
            rb["next_pool_h128"] = rng.uniform(0.0, 1.0, size=(16, 256)).astype(np.float32)
            rb["next_hand_b"] = rng.integers(0, 3, size=(16, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(data_dir, "board_ebm", "chunk_0000.bin"), GN.MLBD_MAGIC, rb)

            bundle = GN.GeneralingBundle()
            res = GN.run_generaling_train(
                bundle, [data_dir], out_dir, dev="cpu", epochs=1.0, batch=8, holdout_every=10,
                seed=7, export_onnx=True, fp16_io=True,
            )
            self.assertGreaterEqual(res["steps"], 1)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "gen.pt")))
            _assert_onnx_hygiene(os.path.join(out_dir, "gen_core.onnx"))
            _assert_onnx_hygiene(os.path.join(out_dir, "board_ebm.onnx"))

    def test_7_multichunk_mlg1_mlg2_join(self):
        """#131.2: Multi-chunk & multi-dir MLG1/MLG2 root join must NEVER alias chunk_0001+
        onto chunk_0000; must support both chunk-local root_id and per-game root_id with
        exact game_id equality while keeping MLG1/MLG2/MLBD byte layouts unchanged."""
        self.assertEqual(GN.MLG1_DTYPE.itemsize % 4, 0)
        self.assertEqual(GN.MLG2_DTYPE.itemsize % 4, 0)
        self.assertEqual(GN.MLBD_DTYPE.itemsize % 4, 0)

        with tempfile.TemporaryDirectory(prefix="mlg_join_") as td:
            d1 = os.path.join(td, "gen1")
            d2 = os.path.join(td, "gen2")

            # gen1/chunk_0000: chunk-local root_id (0, 1, 2) for games 100, 101, 102
            g1_a = np.zeros(3, dtype=GN.MLG1_DTYPE)
            g1_a["game_id"] = np.array([100, 101, 102], dtype=np.uint64)
            g1_a["turn"] = np.array([1, 2, 3], dtype=np.uint16)
            g1_a["visits"] = 32
            g2_a = np.zeros(6, dtype=GN.MLG2_DTYPE)
            g2_a["game_id"] = np.array([100, 100, 101, 101, 102, 102], dtype=np.uint64)
            g2_a["root_id"] = np.array([0, 0, 1, 1, 2, 2], dtype=np.uint32)
            g2_a["visits"] = 8
            GN.write_gen_chunk(os.path.join(d1, "gen_t1", "chunk_0000.bin"), GN.MLG1_MAGIC, g1_a)
            GN.write_gen_chunk(os.path.join(d1, "gen_t2", "chunk_0000.bin"), GN.MLG2_MAGIC, g2_a)

            # gen1/chunk_0001: ALSO uses chunk-local root_id (0, 1) for DIFFERENT games 200, 201!
            g1_b = np.zeros(2, dtype=GN.MLG1_DTYPE)
            g1_b["game_id"] = np.array([200, 201], dtype=np.uint64)
            g1_b["turn"] = np.array([10, 11], dtype=np.uint16)
            g1_b["visits"] = 32
            g2_b = np.zeros(4, dtype=GN.MLG2_DTYPE)
            g2_b["game_id"] = np.array([200, 200, 201, 201], dtype=np.uint64)
            g2_b["root_id"] = np.array([0, 0, 1, 1], dtype=np.uint32)
            g2_b["visits"] = 8
            GN.write_gen_chunk(os.path.join(d1, "gen_t1", "chunk_0001.bin"), GN.MLG1_MAGIC, g1_b)
            GN.write_gen_chunk(os.path.join(d1, "gen_t2", "chunk_0001.bin"), GN.MLG2_MAGIC, g2_b)

            # gen2/chunk_0000: per-game root_id (0, 1 for game 300; 0 for game 301)!
            g1_c = np.zeros(3, dtype=GN.MLG1_DTYPE)
            g1_c["game_id"] = np.array([300, 300, 301], dtype=np.uint64)
            g1_c["turn"] = np.array([4, 5, 6], dtype=np.uint16)
            g1_c["visits"] = 32
            g2_c = np.zeros(6, dtype=GN.MLG2_DTYPE)
            g2_c["game_id"] = np.array([300, 300, 300, 300, 301, 301], dtype=np.uint64)
            g2_c["root_id"] = np.array([0, 0, 1, 1, 0, 0], dtype=np.uint32)  # per-game 0 for 301!
            g2_c["visits"] = 8
            GN.write_gen_chunk(os.path.join(d2, "gen_t1", "chunk_0000.bin"), GN.MLG1_MAGIC, g1_c)
            GN.write_gen_chunk(os.path.join(d2, "gen_t2", "chunk_0000.bin"), GN.MLG2_MAGIC, g2_c)

            r_g1, nf1, r_g2, nf2, groups = GN.read_gen_t1_t2_paired([d1, d2])
            self.assertEqual(nf1, 3)
            self.assertEqual(nf2, 3)
            self.assertEqual(len(r_g1), 8)
            self.assertEqual(len(r_g2), 16)
            # Must recover ALL 8 distinct (game_id, root) groups with zero collisions!
            self.assertEqual(len(groups), 8)
            seen_ridx = set()
            for r_idx, idx_g in groups:
                seen_ridx.add(r_idx)
                self.assertEqual(len(idx_g), 2)
                self.assertTrue(bool(np.all(r_g2["game_id"][idx_g] == r_g1["game_id"][r_idx])))
            self.assertEqual(seen_ridx, set(range(8)))

    def test_8_split_global_rl_joint_train(self):
        """#118.1 + #131.3: Full --t1-split-global + --generaling joint RL training (never falling
        through to legacy), frozen BN bn_stats_crc invariance, warm opt.pt g1->g2 carry-over,
        all 6 data streams (t1/t2/t1e + MLG1/MLG2/MLBD), and all 7 ONNX exports verified."""
        import argparse
        import json
        import subprocess

        rng = np.random.default_rng(88)
        t0, net1, trunk, t2, cfg = _build_tiny_spell_models(seed=88)
        bundle = GN.GeneralingBundle(ch_t2=int(t2.ch), trunk_ch=int(net1.ch), spell_enc_init=t2.spell_enc)
        bn_crc_init = L._bn_stats_crc(net1, t2, t0, bundle)
        w_before = {
            "t0": t0.in_proj.weight.detach().clone(),
            "net1": net1.blocks[0].c1.weight.detach().clone(),
            "t2": t2.kid.weight.detach().clone(),
            "post_film": bundle.post_film.film_proj.weight.detach().clone(),
            "techline": bundle.techline_enc.in_proj.weight.detach().clone(),
            "ebm": bundle.board_ebm.mono_w1.detach().clone(),
        }

        with tempfile.TemporaryDirectory(prefix="sg_rl_joint_") as td:
            data_dir = os.path.join(td, "data_g1")
            out_g1 = os.path.join(td, "nets_g1")
            out_g2 = os.path.join(td, "nets_g2")
            out_cli = os.path.join(td, "nets_cli")

            # Read-only symlink of 1 tiny real board chunk (t1/t2/t1e + sidecar .rosters/.kids/.spells)
            import glob as _glob
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            fh_dir = os.path.join(repo_root, "data/models/minions/board10_spells/fixed_holdout")
            linked_board = False
            if os.path.isdir(fh_dir):
                for sub in ("t1", "t2", "t1e"):
                    matches = sorted(_glob.glob(os.path.join(fh_dir, sub, "chunk_13_00000.*")))
                    if matches:
                        os.makedirs(os.path.join(data_dir, sub), exist_ok=True)
                        for src_p in matches:
                            os.symlink(src_p, os.path.join(data_dir, sub, os.path.basename(src_p)))
                        linked_board = True

            # Write valid MLG1/MLG2/MLBD chunks (with multiple games for train + holdout)
            r1 = np.zeros(16, dtype=GN.MLG1_DTYPE)
            r1["game_id"] = np.arange(1, 17, dtype=np.uint64)
            r1["num_boards"] = 2
            r1["visits"] = 32
            r1["search_q"] = rng.uniform(0.2, 0.8, size=16).astype(np.float32)
            r1["outcome"] = rng.choice([0.0, 1.0], size=16).astype(np.float32)
            r1["t1_world_v"] = r1["search_q"]
            r1["tech_slots"] = rng.uniform(0.0, 1.0, size=(16, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float32)
            r1["gen_scal"] = rng.uniform(0.0, 1.0, size=(16, GN.GEN_SCAL_DIM)).astype(np.float32)
            r1["board_mask"][:, :2] = 1.0
            r1["pool_h128"] = rng.uniform(0.0, 1.0, size=(16, GN.B_MAX, 256)).astype(np.float32)
            r1["hand_b"] = rng.integers(0, 3, size=(16, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(data_dir, "gen_t1", "chunk_0000.bin"), GN.MLG1_MAGIC, r1)

            r2 = np.zeros(24, dtype=GN.MLG2_DTYPE)
            r2["game_id"] = np.repeat(np.arange(1, 9, dtype=np.uint64), 3)
            r2["root_id"] = np.repeat(np.arange(8, dtype=np.uint32), 3)
            r2["visits"] = 12
            r2["multi_ply_q"] = rng.uniform(0.2, 0.8, size=24).astype(np.float32)
            r2["cand_delta"] = rng.uniform(-0.5, 0.5, size=(24, GN.CAND_DELTA_DIM)).astype(np.float32)
            GN.write_gen_chunk(os.path.join(data_dir, "gen_t2", "chunk_0000.bin"), GN.MLG2_MAGIC, r2)

            rb = np.zeros(16, dtype=GN.MLBD_DTYPE)
            rb["game_id"] = np.repeat(np.arange(1, 9, dtype=np.uint64), 2)
            rb["regime_c"] = rng.integers(0, 3, size=16, dtype=np.uint8)
            rb["is_pos"] = np.tile([1, 0], 8).astype(np.uint8)
            rb["visits"] = 20
            rb["m_b_adj"] = rng.integers(0, 10, size=16, dtype=np.uint16)
            rb["inc_me"] = rng.integers(0, 8, size=16, dtype=np.uint16)
            rb["reb_opp"] = rng.integers(0, 6, size=16, dtype=np.uint16)
            rb["m_eff_rem"] = 12
            rb["q_sink"] = 0.5
            rb["pool_h128"] = rng.uniform(0.0, 1.0, size=(16, 256)).astype(np.float32)
            rb["hand_b"] = rng.integers(0, 3, size=(16, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            rb["tech_ctx"] = rng.uniform(-1.0, 1.0, size=(16, GN.D_EMB)).astype(np.float32)
            rb["next_pool_h128"] = rng.uniform(0.0, 1.0, size=(16, 256)).astype(np.float32)
            rb["next_hand_b"] = rng.integers(0, 3, size=(16, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(data_dir, "board_ebm", "chunk_0000.bin"), GN.MLBD_MAGIC, rb)

            def _make_args(out_p, opt_init_p=""):
                return argparse.Namespace(
                    t1_arch="pos:128x2",
                    arch="48x2",
                    t1=None,
                    init=None,
                    out=out_p,
                    epochs=0.015 if linked_board else 1.0,
                    batch=8,
                    t1_batch=8,
                    t1_weight=1.0,
                    prior_weight=1.0,
                    value_weight=1.0,
                    energy_weight=1.0,
                    energy_batch=2,
                    energy_chunk_kids=128,
                    energy_min_group_visits=0,
                    energy_only=False,
                    energy_detach=False,
                    energy_max_gens=0,
                    energy_target="pairwise_ver",
                    energy_tau=0.02,
                    energy_var_l2=5e-3,
                    energy_wf_min_visits=4,
                    t1_min_visits=1,
                    t1_int_min_visits=0,
                    t1_visit_n0=0.0,
                    node_visit_n0=0.0,
                    min_cell_support=1,
                    t2_per_record_norm=True,
                    t2_sub="t2",
                    t2h_min_turns=0,
                    t2h_drop_kids=False,
                    t2h_share=0.0,
                    min_prior_share=0.0,
                    all_visit_targets=False,
                    freeze_bn=True,
                    bn_momentum=None,
                    bn_recal=0,
                    energy_bn_recal=0,
                    freeze_trunk=False,
                    t2_detach=False,
                    t1_node=True,
                    outcome_weight=0.0,
                    outcome_weight_min=None,
                    outcome_weight_max=None,
                    outcome_discount=False,
                    anchor=0.0,
                    lr=3e-4,
                    wd=1e-4,
                    opt_init=opt_init_p,
                    opt_warm_schedule="cosine",
                    adam_no_decay_1d=True,
                    swa_start=0.5,
                    ema_decay=0.0,
                    grad_clip=2.0,
                    holdout_every=5,
                    hash_holdout=True,
                    holdout_energy_max=2,
                    skip_holdout_before=True,
                    fixed_holdout_dir=None,
                    average=None,
                    value_prior_tau=0.0,
                    trunk_lr_scale=1.0,
                    seed=11,
                )

            # Generation 1: train joint split-global + generaling with --freeze-bn
            L.ENERGY_TARGET["kind"] = "pairwise_ver"
            L.ENERGY_TARGET["var_l2"] = 5e-3
            L.ENERGY_TARGET["within_fate_min_visits"] = 4
            args_g1 = _make_args(out_g1)
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            meta1 = GN.run_split_global_rl_train(
                t0, trunk, t2, bundle, [data_dir], out_g1, torch.device("cpu"),
                args_g1, L._fp32, scaler, train_generaling=True,
                energy_arch="conv3x3_pool", kid_move_gather=True, _sl=SL,
            )
            self.assertTrue(meta1["t1_split_global"])
            self.assertTrue(meta1["train_generaling"])
            self.assertEqual(meta1["bn_stats_crc"], bn_crc_init)
            self.assertGreaterEqual(meta1["steps"], 1)
            self.assertIn("gen_t1_mse", meta1["holdout"])
            self.assertIn("gen_t2_energy", meta1["holdout"])
            self.assertIn("ebm_cdf", meta1["holdout"])
            if linked_board:
                self.assertGreater(meta1["records"], 0)
                self.assertGreater(meta1["t1_records"], 0)
                # Every board + FiLM + generaling module received real gradient updates!
                self.assertGreater(float((t0.in_proj.weight.detach() - w_before["t0"]).abs().max()), 0.0)
                self.assertGreater(float((net1.blocks[0].c1.weight.detach() - w_before["net1"]).abs().max()), 0.0)
                self.assertGreater(float((t2.kid.weight.detach() - w_before["t2"]).abs().max()), 0.0)
                self.assertGreater(float((bundle.post_film.film_proj.weight.detach() - w_before["post_film"]).abs().max()), 0.0)
            self.assertGreater(float((bundle.techline_enc.in_proj.weight.detach() - w_before["techline"]).abs().max()), 0.0)
            self.assertGreater(float((bundle.board_ebm.mono_w1.detach() - w_before["ebm"]).abs().max()), 0.0)
            for fn in (
                "t0.pt", "net.pt", "t2.pt", "gen.pt", "opt.pt", "lattice.json", "meta.json",
                "t0.onnx", "tier1_board.onnx", "tier1_world_head.onnx",
                "tier2.onnx", "tier2_energy.onnx", "gen_core.onnx", "board_ebm.onnx",
            ):
                self.assertTrue(os.path.exists(os.path.join(out_g1, fn)), f"missing {fn}")
            for fn in ("t0.onnx", "tier1_board.onnx", "tier1_world_head.onnx", "tier2.onnx", "tier2_energy.onnx", "gen_core.onnx", "board_ebm.onnx"):
                _assert_onnx_hygiene(os.path.join(out_g1, fn))
            with open(os.path.join(out_g1, "lattice.json")) as f:
                lat1 = json.load(f)
            self.assertTrue(lat1["t1_split_global"])
            self.assertTrue(lat1["generaling_enabled"])
            self.assertEqual(lat1["b_max"], GN.B_MAX)
            self.assertEqual(lat1["ctx_dim"], GN.GEN_CTX_DIM)
            self.assertTrue(lat1["in_graph_post_film"])

            # Generation 2: warm-load g1/opt.pt and verify opt_warm_loaded == True & bn_stats_crc unchanged!
            args_g2 = _make_args(out_g2, opt_init_p=os.path.join(out_g1, "opt.pt"))
            meta2 = GN.run_split_global_rl_train(
                t0, trunk, t2, bundle, [data_dir], out_g2, torch.device("cpu"),
                args_g2, L._fp32, scaler, train_generaling=True,
                energy_arch="conv3x3_pool", kid_move_gather=True, _sl=SL,
            )
            self.assertTrue(meta2["opt_warm_loaded"])
            self.assertEqual(meta2["bn_stats_crc"], bn_crc_init)

            # CLI dispatch verification: minions_lattice_learner.py --t1-split-global --generaling
            # MUST execute run_split_global_rl_train (never fall through to legacy!)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["MINIONS_N"] = "10"
            cli_cmd = [
                sys.executable,
                os.path.join(repo_root, "python/minions_lattice_learner.py"),
                "--arb-roster", "--spells-enabled", "--t1-split-world", "--t1-split-global", "--generaling",
                "--t0", os.path.join(out_g1, "t0.pt"),
                "--t1", os.path.join(out_g1, "net.pt"),
                "--init", os.path.join(out_g1, "t2.pt"),
                "--gen-init", os.path.join(out_g1, "gen.pt"),
                "--opt-init", os.path.join(out_g1, "opt.pt"),
                "--t1-arch", "pos:128x2", "--arch", "48x2", "--gpool", "--gpool-se",
                "--kid-move-gather", "--energy-arch", "conv3x3_pool", "--t1-node",
                "--energy-target", "pairwise_ver", "--energy-var-l2", "5e-3", "--energy-wf-min-visits", "4",
                "--data", data_dir, "--out", out_cli,
                "--epochs", "0.005" if linked_board else "0.5",
                "--batch", "8", "--t1-batch", "8", "--energy-batch", "2", "--holdout-energy-max", "2",
                "--lr", "3e-4", "--trunk-lr-scale", "1.0", "--wd", "1e-4", "--adam-no-decay-1d", "--t2-per-record-norm",
                "--freeze-bn", "--skip-holdout-before", "--min-prior-share", "0.0", "--seed", "19",
            ]
            cp = subprocess.run(cli_cmd, env=env, capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, f"CLI failed (rc={cp.returncode}):\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")
            self.assertIn("tier-2 (split-global)", cp.stdout)
            self.assertIn('"t1_split_global": true', cp.stdout)
            self.assertIn('"train_generaling": true', cp.stdout)
            self.assertIn("[opt-init] loaded warm AdamW state", cp.stdout)
            with open(os.path.join(out_cli, "meta.json")) as f:
                cli_meta = json.load(f)
            self.assertTrue(cli_meta["t1_split_global"])
            self.assertTrue(cli_meta["opt_warm_loaded"])
            self.assertEqual(cli_meta["bn_stats_crc"], bn_crc_init)

    def test_9_split_global_loss_parity_and_film_ctx_zero(self):
        """#136 + #134(a,b):
        1. PostCacheFiLM untrained other_boards_b/techline_ctx columns (8:136) are exact 0.0
           even after Phase-0 trains film_proj, while still getting O(1) step-1 grads!
        2. Numerical parity < 1e-6 between `_split_global_losses_arb` vs `L.losses_arb` and
           `_split_global_energy_loss_arb` vs `L.energy_loss_arb` on real `fixed_holdout` records
           at canonical `mu_glob` & `film_gb = 0` (including `per_record_norm`, `stage_weights`,
           `node_visit_n0`, `pairwise_ver`, `pair_rel`, `within_fate`, `var_l2`).
        3. Hard `ValueError` on unsupported legacy flags under `--t1-split-global` RL training."""
        import argparse
        import glob as _glob

        # 1. PostCacheFiLM col 8:136 exact zero invariance + O(1) step-1 grad (#136)
        torch.manual_seed(91)
        pf = GN.PostCacheFiLM()
        self.assertEqual(float(pf.fc1.weight.detach()[:, GN.GLOBAL_SCAL_DIM:].abs().max()), 0.0)
        # Simulate Phase-0 training of film_proj + fc1[:, :8]
        with torch.no_grad():
            pf.film_proj.weight.normal_(0.0, 0.2)
            pf.film_proj.bias.normal_(0.0, 0.05)
        g = torch.randn(6, GN.GLOBAL_SCAL_DIM)
        ob = torch.randn(6, GN.D_EMB)
        tc = torch.randn(6, GN.D_EMB)
        f0 = pf(g, torch.zeros_like(ob), torch.zeros_like(tc))
        f1 = pf(g, ob, tc)
        self.assertEqual(float((f1 - f0).detach().abs().max()), 0.0)
        f1.pow(2).mean().backward()
        self.assertGreater(float(pf.fc1.weight.grad[:, GN.GLOBAL_SCAL_DIM:].abs().max()), 1e-4)

        # Also check on-disk g0_split_global/gen.pt when present
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        g0_gen_p = os.path.join(repo_root, "data/models/minions/board10_gen_v1/nets/g0_split_global/gen.pt")
        if os.path.isfile(g0_gen_p):
            sd_g0 = torch.load(g0_gen_p, map_location="cpu", weights_only=False)
            self.assertEqual(float(sd_g0["post_film.fc1.weight"][:, GN.GLOBAL_SCAL_DIM:].abs().max()), 0.0)

        # 2. Numerical parity < 1e-6 on real fixed_holdout batch (#134(a))
        fh_dir = os.path.join(repo_root, "data/models/minions/board10_spells/fixed_holdout")
        if os.path.isdir(fh_dir):
            t0, net1, trunk, t2, cfg = _build_tiny_spell_models(seed=92)
            t0.eval()
            trunk.eval()
            t2.eval()
            adapter = GN.SplitGlobalT2Adapter(t2).eval()
            pf_zero = GN.PostCacheFiLM(ch=int(t2.ch)).eval()

            with tempfile.TemporaryDirectory(prefix="sg_parity_") as td:
                for sub in ("t2", "t1e"):
                    matches = sorted(_glob.glob(os.path.join(fh_dir, sub, "chunk_13_00000.*")))
                    os.makedirs(os.path.join(td, sub), exist_ok=True)
                    for src_p in matches:
                        os.symlink(src_p, os.path.join(td, sub, os.path.basename(src_p)))

                bank = L.RosterBank(d_unit=cfg["d_unit"])
                recs, kids, t2_rids = L.load_t2_arb([td], bank, sub="t2", n_scalars=cfg["n_global_scalars"])
                es, _, _ = L.ArbESet.from_dirs([td], bank, torch.device("cpu"), n_scalars=cfg["n_global_scalars"])
                bank.to_device(torch.device("cpu"))
                ds = L.ArbT2Set(recs, kids, t2_rids, bank, torch.device("cpu"), lv_slots=cfg["lv_slots"])
                # Canonicalize ds.rscal & es.root_rows_dev to mu_glob so identity canonicalization holds
                ds.rscal.copy_(GN.canonicalize_rscal_global(ds.rscal, strip_money_from_nw=True))
                orig_root_rows_dev = es.root_rows_dev
                def _canon_root_rows_dev(g_cpu):
                    rids_r, rb_r, rt_r, rr_r, rs_r = orig_root_rows_dev(g_cpu)
                    return rids_r, rb_r, rt_r, rr_r, GN.canonicalize_rscal_global(rs_r, strip_money_from_nw=True)
                es.root_rows_dev = _canon_root_rows_dev
                idx = torch.arange(min(16, ds.n), dtype=torch.long)

                with torch.no_grad():
                    # Standard mode
                    lp_l, lv_l, ln_l, _ = L.losses_arb(t0, trunk, t2, ds, idx, grad_trunk=False)
                    lp_s, lv_s, ln_s, _ = GN._split_global_losses_arb(t0, trunk, adapter, pf_zero, ds, idx, grad_trunk=False)
                    self.assertLess(abs(float(lp_s - lp_l)), 1e-6)
                    self.assertLess(abs(float(lv_s - lv_l)), 1e-6)
                    self.assertLess(abs(float(ln_s - ln_l)), 1e-6)

                    # Production recipe knobs: per_record_norm + stage_weights + node_visit_n0
                    ds.per_record_norm = True
                    ds.stage_weights = [1.5, 1.5, 0.5]
                    lp_l2, lv_l2, ln_l2, _ = L.losses_arb(t0, trunk, t2, ds, idx, grad_trunk=False, node_visit_n0=16.0)
                    lp_s2, lv_s2, ln_s2, _ = GN._split_global_losses_arb(t0, trunk, adapter, pf_zero, ds, idx, grad_trunk=False, node_visit_n0=16.0)
                    self.assertLess(abs(float(lp_s2 - lp_l2)), 1e-6)
                    self.assertLess(abs(float(lv_s2 - lv_l2)), 1e-6)
                    self.assertLess(abs(float(ln_s2 - ln_l2)), 1e-6)

                    # Energy loss parity under full pairwise_ver recipe (identical subset RNG seed!)
                    if es.n > 0:
                        g_b = torch.arange(min(4, es.n), dtype=torch.long)
                        saved_et = dict(L.ENERGY_TARGET)
                        try:
                            L.ENERGY_TARGET.update(
                                kind="pairwise_ver",
                                pair_rel=True,
                                within_fate_weight=0.5,
                                within_fate_dq=0.006,
                                within_fate_min_visits=4,
                                var_l2=5e-3,
                                l2=0.0,
                                v0_distill_weight=0.0,
                            )
                            L.ENERGY_TARGET["rng"] = np.random.default_rng(12345)
                            le_l, _ = L.energy_loss_arb(t0, trunk, t2, es, g_b, grad_trunk=False)
                            L.ENERGY_TARGET["rng"] = np.random.default_rng(12345)
                            le_s, _ = GN._split_global_energy_loss_arb(t0, trunk, adapter, pf_zero, es, g_b, grad_trunk=False)
                            self.assertLess(abs(float(le_s - le_l)), 1e-6)
                        finally:
                            L.ENERGY_TARGET.clear()
                            L.ENERGY_TARGET.update(saved_et)

        # 3. Hard error on unsupported legacy flags under --t1-split-global RL (#134(b))
        t0, net1, trunk, t2, _ = _build_tiny_spell_models(seed=93)
        bundle = GN.GeneralingBundle(ch_t2=int(t2.ch), trunk_ch=int(net1.ch), spell_enc_init=t2.spell_enc)
        bad_args = argparse.Namespace(t1_trunk=True, t1_int8=False, distill_t1="", teacher=None, t2h_prior_q=0.0, t2h_prior_temp=1.0, bn_recal_sub="")
        with self.assertRaises(ValueError):
            GN.run_split_global_rl_train(
                t0, trunk, t2, bundle, [], "/tmp/unused_out", torch.device("cpu"),
                bad_args, L._fp32, torch.amp.GradScaler("cpu", enabled=False),
            )

    def test_10_gen_core_z_override_and_pure_gen_safety_guards(self):
        """#161 / #160.2 / #160.3a:
        1. `gen_core.onnx` static `z_override: f16[G, 5, 64]` + `use_z_override: f16[G, 5, 1]`:
           - `use_z_override=0` matches `board_sum(pool_h128, hand_b)` bit-exact regardless of `z_override`
           - `use_z_override=1` bypasses `board_sum` and emits `z_override * board_mask` regardless of `pool_h128`/`hand_b`
           - Per-board mixed `use_z_override` (board 0 = 1.0, board 1 = 0.0) works cleanly
        2. Pure `MLG1`/`MLG2`/`MLBD` RL (zero board chunks) AND partial `t1/`-only safety guard:
           - Freezes `t0`, `net1`, `t2` bit-identically (`max_diff == 0.0`, `bn_stats_crc` unchanged)
           - Trains `GenCore` + `BoardEbm` cleanly, exports all 7 ONNX files, and warm-loads `opt.pt` on `g2`!
        3. Default `--generaling` RL with full board chunks (`trunk_lr_scale=None`) freezes `PosNetArb`!"""
        import argparse
        import glob as _glob

        rng = np.random.default_rng(161)
        torch.manual_seed(161)
        bundle = GN.GeneralingBundle().eval()

        # 1. gen_core.onnx z_override / use_z_override (both FP32 & FP16-IO)
        with tempfile.TemporaryDirectory(prefix="gc_zovr_") as td:
            p32 = os.path.join(td, "gen_core_f32.onnx")
            p16 = os.path.join(td, "gen_core_f16.onnx")
            GN.export_gen_core_onnx(bundle, p32, dev="cpu", fp16_io=False)
            GN.export_gen_core_onnx(bundle, p16, dev="cpu", fp16_io=True)
            _assert_onnx_hygiene(p32)
            m16 = _assert_onnx_hygiene(p16)
            inp_dt = {vi.name: vi.type.tensor_type.elem_type for vi in m16.graph.input}
            self.assertEqual(inp_dt["z_override"], onnx.TensorProto.FLOAT16)
            self.assertEqual(inp_dt["use_z_override"], onnx.TensorProto.FLOAT16)

            s32 = _ort_session(p32)
            g_n, m_n = 2, 4
            bmask = np.array([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0]], dtype=np.float32)
            base_feed = {
                "tech_slots": rng.uniform(-1.0, 1.0, size=(g_n, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float32),
                "gen_scal": rng.uniform(0.0, 1.0, size=(g_n, GN.GEN_SCAL_DIM)).astype(np.float32),
                "pool_h128": rng.uniform(-1.0, 1.0, size=(g_n, GN.B_MAX, 256)).astype(np.float32),
                "hand_b": rng.integers(0, 3, size=(g_n, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8),
                "board_mask": bmask,
                "global_scal": rng.uniform(0.0, 1.0, size=(g_n, GN.GLOBAL_SCAL_DIM)).astype(np.float32),
                "grp": np.array([0, 0, 1, 1], dtype=np.int32),
                "cand_delta": rng.uniform(-0.5, 0.5, size=(m_n, GN.CAND_DELTA_DIM)).astype(np.float32),
            }
            z_ovr = rng.uniform(-2.0, 2.0, size=(g_n, GN.B_MAX, GN.D_EMB)).astype(np.float32)
            u0 = np.zeros((g_n, GN.B_MAX, 1), dtype=np.float32)
            u1 = np.ones((g_n, GN.B_MAX, 1), dtype=np.float32)

            # use_z_override=0: bit-exact invariant to z_override!
            out_u0_zero = s32.run(None, base_feed | {"z_override": np.zeros_like(z_ovr), "use_z_override": u0})
            out_u0_rand = s32.run(None, base_feed | {"z_override": z_ovr, "use_z_override": u0})
            for a_, b_ in zip(out_u0_zero, out_u0_rand):
                self.assertEqual(float(np.max(np.abs(a_ - b_))), 0.0)

            # use_z_override=1: z_boards == z_override * board_mask and invariant to pool_h128/hand_b!
            out_u1_a = s32.run(None, base_feed | {"z_override": z_ovr, "use_z_override": u1})
            out_u1_b = s32.run(
                None,
                base_feed | {
                    "pool_h128": rng.uniform(-5.0, 5.0, size=(g_n, GN.B_MAX, 256)).astype(np.float32),
                    "hand_b": np.zeros((g_n, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8),
                    "z_override": z_ovr,
                    "use_z_override": u1,
                },
            )
            for a_, b_ in zip(out_u1_a, out_u1_b):
                self.assertEqual(float(np.max(np.abs(a_ - b_))), 0.0)
            expected_zb = z_ovr * bmask[:, :, None]
            self.assertLess(float(np.max(np.abs(out_u1_a[1] - expected_zb))), 1e-6)

            # Mixed per-board: board 0 uses z_override, board 1 uses board_sum
            u_mix = np.zeros((g_n, GN.B_MAX, 1), dtype=np.float32)
            u_mix[:, 0, 0] = 1.0
            out_mix = s32.run(None, base_feed | {"z_override": z_ovr, "use_z_override": u_mix})
            self.assertLess(float(np.max(np.abs(out_mix[1][:, 0] - z_ovr[:, 0]))), 1e-6)
            self.assertLess(float(np.max(np.abs(out_mix[1][:, 1] - out_u0_zero[1][:, 1]))), 1e-6)

        # 2 & 3. Pure-gen RL + partial t1/-only safety guard + default frozen trunk under --generaling
        def _write_mlg(d_path):
            r1 = np.zeros(16, dtype=GN.MLG1_DTYPE)
            r1["game_id"] = np.arange(1, 17, dtype=np.uint64)
            r1["num_boards"] = 2
            r1["visits"] = 32
            r1["search_q"] = rng.uniform(0.2, 0.8, size=16).astype(np.float32)
            r1["outcome"] = rng.choice([0.0, 1.0], size=16).astype(np.float32)
            r1["t1_world_v"] = r1["search_q"]
            r1["tech_slots"] = rng.uniform(0.0, 1.0, size=(16, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float32)
            r1["gen_scal"] = rng.uniform(0.0, 1.0, size=(16, GN.GEN_SCAL_DIM)).astype(np.float32)
            r1["board_mask"][:, :2] = 1.0
            r1["pool_h128"] = rng.uniform(0.0, 1.0, size=(16, GN.B_MAX, 256)).astype(np.float32)
            r1["hand_b"] = rng.integers(0, 3, size=(16, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(d_path, "gen_t1", "chunk_0000.bin"), GN.MLG1_MAGIC, r1)
            r2 = np.zeros(24, dtype=GN.MLG2_DTYPE)
            r2["game_id"] = np.repeat(np.arange(1, 9, dtype=np.uint64), 3)
            r2["root_id"] = np.repeat(np.arange(8, dtype=np.uint32), 3)
            r2["visits"] = 12
            r2["multi_ply_q"] = rng.uniform(0.2, 0.8, size=24).astype(np.float32)
            r2["cand_delta"] = rng.uniform(-0.5, 0.5, size=(24, GN.CAND_DELTA_DIM)).astype(np.float32)
            GN.write_gen_chunk(os.path.join(d_path, "gen_t2", "chunk_0000.bin"), GN.MLG2_MAGIC, r2)
            rb = np.zeros(16, dtype=GN.MLBD_DTYPE)
            rb["game_id"] = np.repeat(np.arange(1, 9, dtype=np.uint64), 2)
            rb["regime_c"] = rng.integers(0, 3, size=16, dtype=np.uint8)
            rb["is_pos"] = np.tile([1, 0], 8).astype(np.uint8)
            rb["visits"] = 20
            rb["m_b_adj"] = rng.integers(0, 10, size=16, dtype=np.uint16)
            rb["inc_me"] = rng.integers(0, 8, size=16, dtype=np.uint16)
            rb["reb_opp"] = rng.integers(0, 6, size=16, dtype=np.uint16)
            rb["m_eff_rem"] = 12
            rb["q_sink"] = 0.5
            rb["pool_h128"] = rng.uniform(0.0, 1.0, size=(16, 256)).astype(np.float32)
            rb["hand_b"] = rng.integers(0, 3, size=(16, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            rb["tech_ctx"] = rng.uniform(-1.0, 1.0, size=(16, GN.D_EMB)).astype(np.float32)
            rb["next_pool_h128"] = rng.uniform(0.0, 1.0, size=(16, 256)).astype(np.float32)
            rb["next_hand_b"] = rng.integers(0, 3, size=(16, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(d_path, "board_ebm", "chunk_0000.bin"), GN.MLBD_MAGIC, rb)

        def _base_args(out_p, opt_init_p=""):
            return argparse.Namespace(
                t1_arch="pos:128x2", arch="48x2", t1=None, init=None, out=out_p,
                epochs=1.0, batch=8, t1_batch=8, t1_weight=1.0, prior_weight=1.0, value_weight=1.0,
                energy_weight=1.0, energy_batch=2, energy_chunk_kids=128, energy_min_group_visits=0,
                energy_only=False, energy_detach=False, energy_max_gens=0, energy_target="pairwise_ver",
                energy_tau=0.02, energy_var_l2=5e-3, energy_wf_min_visits=4, t1_min_visits=1,
                t1_int_min_visits=0, t1_visit_n0=0.0, node_visit_n0=0.0, min_cell_support=1,
                t2_per_record_norm=True, t2_sub="t2", t2h_min_turns=0, t2h_drop_kids=False,
                t2h_share=0.0, min_prior_share=0.0, all_visit_targets=False, freeze_bn=True,
                bn_momentum=None, bn_recal=0, energy_bn_recal=0, freeze_trunk=False, t2_detach=False,
                t1_node=True, outcome_weight=0.0, outcome_weight_min=None, outcome_weight_max=None,
                outcome_discount=False, anchor=0.0, lr=3e-4, wd=1e-4, opt_init=opt_init_p,
                opt_warm_schedule="cosine", adam_no_decay_1d=True, swa_start=0.0, ema_decay=0.0,
                grad_clip=2.0, holdout_every=5, hash_holdout=True, holdout_energy_max=2,
                skip_holdout_before=True, fixed_holdout_dir=None, average=None, value_prior_tau=0.0,
                trunk_lr_scale=None, seed=21,
            )

        with tempfile.TemporaryDirectory(prefix="pure_gen_guard_") as td:
            # Case A: Pure MLG1/MLG2/MLBD (zero board chunks) + --fixed-holdout-dir gen metrics (#197.3)
            d_pure = os.path.join(td, "d_pure")
            d_fho_gen = os.path.join(td, "d_fho_gen")
            _write_mlg(d_pure)
            _write_mlg(d_fho_gen)
            t0, net1, trunk, t2, _ = _build_tiny_spell_models(seed=162)
            b_pure = GN.GeneralingBundle(ch_t2=int(t2.ch), trunk_ch=int(net1.ch), spell_enc_init=t2.spell_enc)
            crc0 = L._bn_stats_crc(net1, t2, t0, b_pure)
            t0_w0 = t0.in_proj.weight.detach().clone()
            n1_w0 = net1.blocks[0].c1.weight.detach().clone()
            t2_w0 = t2.kid.weight.detach().clone()
            gen_w0 = b_pure.techline_enc.in_proj.weight.detach().clone()

            o1 = os.path.join(td, "o_pure_1")
            o2 = os.path.join(td, "o_pure_2")
            sc = torch.amp.GradScaler("cpu", enabled=False)
            args_o1 = _base_args(o1)
            args_o1.fixed_holdout_dir = d_fho_gen
            args_o1.skip_holdout_before = False
            m1 = GN.run_split_global_rl_train(t0, trunk, t2, b_pure, [d_pure], o1, torch.device("cpu"), args_o1, L._fp32, sc, train_generaling=True, _sl=SL)
            self.assertTrue(m1["freeze_trunk"] and m1["freeze_t2_board"])
            self.assertEqual(m1["bn_stats_crc"], crc0)
            self.assertEqual(float((t0.in_proj.weight.detach() - t0_w0).abs().max()), 0.0)
            self.assertEqual(float((net1.blocks[0].c1.weight.detach() - n1_w0).abs().max()), 0.0)
            self.assertEqual(float((t2.kid.weight.detach() - t2_w0).abs().max()), 0.0)
            self.assertGreater(float((b_pure.techline_enc.in_proj.weight.detach() - gen_w0).abs().max()), 0.0)
            for fh_key in ("fixed_holdout_before", "fixed_holdout"):
                fh_m = m1[fh_key]
                self.assertIsNotNone(fh_m, f"{fh_key} must be populated for MLG-only --fixed-holdout-dir")
                for metric_k in ("gen_t1_mse", "gen_t2_energy", "gen_t2_v_mse", "ebm_cdf", "ebm_znext", "prop_fkl"):
                    self.assertIn(metric_k, fh_m, f"{fh_key} missing {metric_k}")
                    self.assertTrue(np.isfinite(fh_m[metric_k]) and fh_m[metric_k] > 0.0, f"{fh_key}[{metric_k}]={fh_m[metric_k]}")
            for fn in ("t0.onnx", "tier1_board.onnx", "tier1_world_head.onnx", "tier2.onnx", "tier2_energy.onnx", "gen_core.onnx", "board_ebm.onnx"):
                _assert_onnx_hygiene(os.path.join(o1, fn))
            m2 = GN.run_split_global_rl_train(t0, trunk, t2, b_pure, [d_pure], o2, torch.device("cpu"), _base_args(o2, os.path.join(o1, "opt.pt")), L._fp32, sc, train_generaling=True, _sl=SL)
            self.assertTrue(m2["opt_warm_loaded"])
            self.assertEqual(m2["bn_stats_crc"], crc0)

            # Case B: Partial t1/-only + MLG1/MLG2/MLBD -> MUST freeze t0/net1/t2 completely!
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            fh_dir = os.path.join(repo_root, "data/models/minions/board10_spells/fixed_holdout")
            if os.path.isdir(fh_dir):
                d_part = os.path.join(td, "d_part")
                _write_mlg(d_part)
                os.makedirs(os.path.join(d_part, "t1"), exist_ok=True)
                for src_p in sorted(_glob.glob(os.path.join(fh_dir, "t1", "chunk_13_00000.*"))):
                    os.symlink(src_p, os.path.join(d_part, "t1", os.path.basename(src_p)))
                t0p, net1p, trunkp, t2p, _ = _build_tiny_spell_models(seed=163)
                bp = GN.GeneralingBundle(ch_t2=int(t2p.ch), trunk_ch=int(net1p.ch), spell_enc_init=t2p.spell_enc)
                n1p0 = net1p.blocks[0].c1.weight.detach().clone()
                t2p0 = t2p.blocks[0].c1.weight.detach().clone()
                op = os.path.join(td, "o_part")
                mp = GN.run_split_global_rl_train(t0p, trunkp, t2p, bp, [d_part], op, torch.device("cpu"), _base_args(op), L._fp32, sc, train_generaling=True, _sl=SL)
                self.assertTrue(mp["freeze_trunk"] and mp["freeze_t2_board"])
                self.assertEqual(float((net1p.blocks[0].c1.weight.detach() - n1p0).abs().max()), 0.0)
                self.assertEqual(float((t2p.blocks[0].c1.weight.detach() - t2p0).abs().max()), 0.0)

    def test_11_mlgc_sidecar_and_joint_post_film_techline_grad(self):
        """Verify `MLGC` v1 `.gctx` sidecar (`rec_bytes == 1400`, `tech_slots: f16[24,28]`,
        `gen_scal: f16[28]`):
        1. Binary round-trip, `None` when absent on legacy dirs, fail-fast `ValueError` on
           partial or length-mismatched sidecars.
        2. Full joint `--t1-split-global --generaling` RL with `t1/ + t2/ + t1e/` + 1:1 `.gctx` +
           `MLG1/MLG2/MLBD`:
           - `PosNetArb` (`t0_net` + `net1`) stays frozen (`0.0` drift, `bn_stats_crc` unchanged)
           - `post_film.fc1.weight[:, 72:136]` (inside `64:136`, `techline_ctx`) becomes strictly
             non-zero via live `techline_enc` recomputation, while `other_boards_b` (`8:72`) stays `0.0`
           - `T2NetArb` + `GenCore` + `BoardEbm` train jointly and export all 7 ONNX graphs cleanly!"""
        import argparse
        import glob as _glob
        import tempfile
        import minions_steps_learner as SL

        self.assertEqual(GN.MLGC_DTYPE.itemsize, 1400)
        self.assertEqual(GN.MLGC_REC_BYTES, 1400)

        rng = np.random.default_rng(209)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fh_dir = os.path.join(repo_root, "data/models/minions/board10_spells/fixed_holdout")
        if not os.path.isdir(fh_dir):
            self.skipTest("board10_spells/fixed_holdout not present")

        # Legacy dir without .gctx MUST return None cleanly
        self.assertIsNone(GN.read_gctx_for_chunks([fh_dir], "t1"))
        self.assertIsNone(GN.read_gctx_for_chunks([fh_dir], "t2"))
        self.assertIsNone(GN.read_gctx_for_chunks([fh_dir], "t1e"))

        def _make_gctx(n_rec):
            arr = np.zeros(n_rec, dtype=GN.MLGC_DTYPE)
            arr["tech_slots"] = rng.uniform(-1.0, 1.0, size=(n_rec, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float16)
            arr["gen_scal"] = rng.uniform(-1.0, 1.0, size=(n_rec, GN.GEN_SCAL_DIM)).astype(np.float16)
            return arr

        def _write_mlg(d_path):
            r1 = np.zeros(12, dtype=GN.MLG1_DTYPE)
            r1["game_id"] = np.repeat(np.arange(1, 5, dtype=np.uint64), 3)
            r1["turn"] = np.tile(np.arange(3, dtype=np.uint16), 4)
            r1["num_boards"] = 1
            r1["visits"] = 24
            r1["search_q"] = rng.uniform(0.2, 0.8, size=12).astype(np.float32)
            r1["outcome"] = 0.5
            r1["t1_world_v"] = 0.5
            r1["tech_slots"] = rng.uniform(-1.0, 1.0, size=(12, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float32)
            r1["gen_scal"] = rng.uniform(-1.0, 1.0, size=(12, GN.GEN_SCAL_DIM)).astype(np.float32)
            r1["board_mask"][:, 0] = 1.0
            r1["pool_h128"] = rng.uniform(0.0, 1.0, size=(12, GN.B_MAX, 256)).astype(np.float32)
            r1["hand_b"] = rng.integers(0, 3, size=(12, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(d_path, "gen_t1", "chunk_0000.bin"), GN.MLG1_MAGIC, r1)

            r2 = np.zeros(24, dtype=GN.MLG2_DTYPE)
            for i in range(12):
                for j in range(2):
                    k = 2 * i + j
                    r2[k]["game_id"] = r1[i]["game_id"]
                    r2[k]["root_id"] = i
                    r2[k]["visits"] = 8 + 4 * j
                    r2[k]["multi_ply_q"] = 0.4 + 0.15 * j
                    r2[k]["cand_delta"] = rng.uniform(-0.5, 0.5, size=GN.CAND_DELTA_DIM).astype(np.float32)
            GN.write_gen_chunk(os.path.join(d_path, "gen_t2", "chunk_0000.bin"), GN.MLG2_MAGIC, r2)

            rb = np.zeros(12, dtype=GN.MLBD_DTYPE)
            rb["game_id"] = np.repeat(np.arange(1, 5, dtype=np.uint64), 3)
            rb["regime_c"] = rng.integers(0, GN.NUM_REGIMES, size=12, dtype=np.uint8)
            rb["is_pos"] = (np.arange(12) % 2 == 0).astype(np.uint8)
            rb["visits"] = 8
            rb["m_b_adj"] = rng.integers(0, 8, size=12, dtype=np.uint16)
            rb["inc_me"] = rng.integers(0, 6, size=12, dtype=np.uint16)
            rb["reb_opp"] = rng.integers(0, 6, size=12, dtype=np.uint16)
            rb["m_eff_rem"] = 12
            rb["q_sink"] = 0.5
            rb["pool_h128"] = rng.uniform(0.0, 1.0, size=(12, 256)).astype(np.float32)
            rb["hand_b"] = rng.integers(0, 3, size=(12, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            rb["tech_ctx"] = rng.uniform(-1.0, 1.0, size=(12, GN.D_EMB)).astype(np.float32)
            rb["next_pool_h128"] = rng.uniform(0.0, 1.0, size=(12, 256)).astype(np.float32)
            rb["next_hand_b"] = rng.integers(0, 3, size=(12, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(d_path, "board_ebm", "chunk_0000.bin"), GN.MLBD_MAGIC, rb)

        with tempfile.TemporaryDirectory(prefix="mlgc_joint_") as td:
            d_joint = os.path.join(td, "d_joint")
            _write_mlg(d_joint)
            # Symlink 1 real chunk each of t1/, t2/, t1e/ from fixed_holdout and write 1:1 .gctx sidecars
            bank_probe = L.RosterBank(d_unit=20)
            for sub in ("t1", "t2", "t1e"):
                os.makedirs(os.path.join(d_joint, sub), exist_ok=True)
                bins = sorted(_glob.glob(os.path.join(fh_dir, sub, "chunk_*.bin")))
                self.assertTrue(len(bins) > 0, f"missing {sub} chunk in {fh_dir}")
                stem = os.path.basename(bins[0])[:-4]
                for src_p in sorted(_glob.glob(os.path.join(fh_dir, sub, stem + ".*"))):
                    os.symlink(src_p, os.path.join(d_joint, sub, os.path.basename(src_p)))
            r1_p, _, _ = L.load_t1_arb([d_joint], bank_probe, n_scalars=50)
            r2_p, _, _ = L.load_t2_arb([d_joint], bank_probe, sub="t2", n_scalars=50)
            _, _, keep_e_p = L.ArbESet.from_dirs([d_joint], bank_probe, torch.device("cpu"), n_scalars=50)
            self.assertGreater(len(r1_p), 0)
            self.assertGreater(len(r2_p), 0)
            self.assertGreater(len(keep_e_p), 0)

            g1_arr = _make_gctx(len(r1_p))
            g2_arr = _make_gctx(len(r2_p))
            ge_arr = _make_gctx(len(keep_e_p))
            t1_bin = sorted(_glob.glob(os.path.join(d_joint, "t1", "chunk_*.bin")))[0]
            t2_bin = sorted(_glob.glob(os.path.join(d_joint, "t2", "chunk_*.bin")))[0]
            te_bin = sorted(_glob.glob(os.path.join(d_joint, "t1e", "chunk_*.bin")))[0]
            GN.write_gctx_chunk(t1_bin[:-4] + ".gctx", g1_arr)
            GN.write_gctx_chunk(t2_bin[:-4] + ".gctx", g2_arr)
            GN.write_gctx_chunk(te_bin[:-4] + ".gctx", ge_arr)

            # Verify exact round-trip for all 3 subdirs
            s1 = GN.read_gctx_for_chunks([d_joint], "t1", expected_n=len(r1_p))
            s2 = GN.read_gctx_for_chunks([d_joint], "t2", expected_n=len(r2_p))
            se = GN.read_gctx_for_chunks([d_joint], "t1e", expected_n=len(keep_e_p))
            self.assertTrue(np.array_equal(s1.tech_slots.numpy(), g1_arr["tech_slots"]))
            self.assertTrue(np.array_equal(s1.gen_scal.numpy(), g1_arr["gen_scal"]))
            self.assertEqual(len(s2), len(r2_p))
            self.assertEqual(len(se), len(keep_e_p))
            # Mismatched expected_n must fail fast
            with self.assertRaises(ValueError):
                GN.read_gctx_for_chunks([d_joint], "t1e", expected_n=len(keep_e_p) + 1)

            # Build Phase-0-like models: post_film.film_proj non-zero (trained on gscal),
            # while post_film.fc1.weight[:, 8:] == 0.0 (zero Phase-1 step-0 shock).
            t0, net1, trunk, t2, _ = _build_tiny_spell_models(seed=209)
            bundle = GN.GeneralingBundle(ch_t2=int(t2.ch), trunk_ch=int(net1.ch), spell_enc_init=t2.spell_enc)
            with torch.no_grad():
                torch.manual_seed(209)
                bundle.post_film.film_proj.weight.normal_(0.0, 0.05)
                bundle.post_film.fc1.weight[:, GN.GLOBAL_SCAL_DIM:].zero_()
            self.assertEqual(float(bundle.post_film.fc1.weight[:, GN.GLOBAL_SCAL_DIM:].abs().max()), 0.0)

            crc0 = L._bn_stats_crc(net1, t2, t0, bundle)
            t0_w0 = t0.in_proj.weight.detach().clone()
            n1_w0 = net1.blocks[0].c1.weight.detach().clone()
            t2_w0 = t2.kid.weight.detach().clone()
            gen_w0 = bundle.techline_enc.in_proj.weight.detach().clone()

            out_dir = os.path.join(td, "out_joint_gctx")
            args = argparse.Namespace(
                t1_arch="pos:128x2", arch="48x2", t1=None, init=None, out=out_dir,
                epochs=0.05, batch=16, t1_batch=16, t1_weight=1.0, prior_weight=1.0, value_weight=1.0,
                energy_weight=1.0, energy_batch=4, energy_chunk_kids=128, energy_min_group_visits=0,
                energy_only=False, energy_detach=False, energy_max_gens=0, energy_target="pairwise_ver",
                energy_tau=0.02, energy_var_l2=5e-3, energy_wf_min_visits=4, t1_min_visits=1,
                t1_int_min_visits=0, t1_visit_n0=0.0, node_visit_n0=0.0, min_cell_support=1,
                t2_per_record_norm=True, t2_sub="t2", t2h_min_turns=0, t2h_drop_kids=False,
                t2h_share=0.0, min_prior_share=0.0, all_visit_targets=False, freeze_bn=True,
                bn_momentum=None, bn_recal=0, energy_bn_recal=0, freeze_trunk=False, t2_detach=False,
                t1_node=True, outcome_weight=0.0, outcome_weight_min=None, outcome_weight_max=None,
                outcome_discount=False, anchor=0.0, lr=1e-3, wd=1e-4, opt_init="",
                opt_warm_schedule="cosine", adam_no_decay_1d=True, swa_start=0.0, ema_decay=0.0,
                grad_clip=2.0, holdout_every=10, hash_holdout=True, holdout_energy_max=2,
                skip_holdout_before=False, fixed_holdout_dir=d_joint, average=None, value_prior_tau=0.0,
                trunk_lr_scale=None, seed=209,
            )
            sc = torch.amp.GradScaler("cpu", enabled=False)
            meta = GN.run_split_global_rl_train(
                t0, trunk, t2, bundle, [d_joint], out_dir, torch.device("cpu"), args, L._fp32, sc,
                train_generaling=True, _sl=SL,
            )
            self.assertTrue(meta["gctx_enabled"])
            self.assertFalse(meta["freeze_trunk"])
            self.assertAlmostEqual(meta["trunk_lr_scale"], 1.0)
            self.assertFalse(meta["freeze_t2_board"])
            self.assertEqual(meta["bn_stats_crc"], crc0)
            # Full joint RL trains PosNetArb (t0 + net1), T2NetArb, and GenCore together!
            self.assertGreater(float((t0.in_proj.weight.detach() - t0_w0).abs().max()), 0.0)
            self.assertGreater(float((net1.blocks[0].c1.weight.detach() - n1_w0).abs().max()), 0.0)
            self.assertGreater(float((t2.kid.weight.detach() - t2_w0).abs().max()), 0.0)
            self.assertGreater(float((bundle.techline_enc.in_proj.weight.detach() - gen_w0).abs().max()), 0.0)
            # Explicit freeze_trunk=True must still hold PosNetArb (t0 + net1) at exact 0.0 drift!
            t0_f0 = t0.in_proj.weight.detach().clone()
            n1_f0 = net1.blocks[0].c1.weight.detach().clone()
            args_f = copy.copy(args)
            args_f.freeze_trunk = True
            args_f.out = os.path.join(td, "out_joint_gctx_frozen")
            meta_f = GN.run_split_global_rl_train(
                t0, trunk, t2, bundle, [d_joint], args_f.out, torch.device("cpu"), args_f, L._fp32, sc,
                train_generaling=True, _sl=SL,
            )
            self.assertTrue(meta_f["freeze_trunk"])
            self.assertAlmostEqual(meta_f["trunk_lr_scale"], 0.0)
            self.assertEqual(meta_f["bn_stats_crc"], crc0)
            self.assertEqual(float((t0.in_proj.weight.detach() - t0_f0).abs().max()), 0.0)
            self.assertEqual(float((net1.blocks[0].c1.weight.detach() - n1_f0).abs().max()), 0.0)
            # post_film.fc1[:, 72:136] (techline_ctx, inside 64:136) MUST become non-zero!
            w_tctx = float(bundle.post_film.fc1.weight[:, GN.GLOBAL_SCAL_DIM + GN.D_EMB :].abs().max())
            w_other = float(bundle.post_film.fc1.weight[:, GN.GLOBAL_SCAL_DIM : GN.GLOBAL_SCAL_DIM + GN.D_EMB].abs().max())
            self.assertGreater(w_tctx, 0.0, "post_film.fc1[:, 72:136] (techline_ctx) must receive grad & become non-zero!")
            self.assertEqual(w_other, 0.0, "post_film.fc1[:, 8:72] (other_boards_b) must stay 0.0 at B=1!")
            # fixed_holdout_before & fixed_holdout populated with both board & gen metrics
            for fh_k in ("fixed_holdout_before", "fixed_holdout"):
                self.assertIsNotNone(meta[fh_k])
                self.assertIn("prior", meta[fh_k])
                self.assertIn("gen_t1_mse", meta[fh_k])
            # All 7 ONNX exports pass hygiene
            for fn in ("t0.onnx", "tier1_board.onnx", "tier1_world_head.onnx", "tier2.onnx", "tier2_energy.onnx", "gen_core.onnx", "board_ebm.onnx"):
                _assert_onnx_hygiene(os.path.join(out_dir, fn))

    def test_12_counterfactual_global_scalars_and_holdout_chunks(self):
        """Verify counterfactual `(money, scores, turns)` perturbation exact physical consistency
        for T1, T2, and T1E, `canonicalize_rscal_global` invariance, shift-invariant `_energy_cf_delta_loss`,
        and `holdout()` OOM chunk-size bounds (<= 512)."""
        torch.manual_seed(1212)
        ns = L.N_GLOBAL_SCALARS_S50
        B = 64
        # Build realistic Rust-exact integer-backed rscal
        rscal = torch.randn(B, ns) * 0.25
        m0 = torch.randint(0, 18, (B,)).float()
        m1 = torch.randint(0, 18, (B,)).float()
        board_nw = torch.randint(-40, 41, (B,)).float()
        tl = torch.randint(1, 31, (B,)).float()
        p_me = torch.randint(1, 4, (B,)).float()
        p_op = torch.randint(1, 4, (B,)).float()
        rscal[:, 0] = m0 / 10.0
        rscal[:, 1] = m1 / 10.0
        rscal[:, 4] = tl / 30.0
        rscal[:, 5] = (board_nw + m0 - m1) / 20.0
        rscal[:, 13] = p_me / 3.0
        rscal[:, 14] = p_op / 3.0
        rscal[:, 15] = (p_op - p_me) / 3.0
        rscal[:, 16] = (p_me > 1.0).float()
        rscal[:, 17] = (p_op > 1.0).float()

        untouched_idx = [i for i in range(ns) if i not in GN.GLOBAL_RSCAL_IDX and i != 5]
        g = torch.Generator().manual_seed(42)

        # 1. p_cf=0.0 is a bit-exact no-op
        r_noop, m_noop = GN.perturb_global_scalars_cf(rscal, generator=g, p_cf=0.0)
        self.assertTrue(torch.equal(r_noop, rscal))
        self.assertFalse(bool(m_noop.any()))

        # 2. T1 counterfactual (`nscal=None`)
        r_cf1, cf_m1 = GN.perturb_global_scalars_cf(rscal, generator=g, p_cf=1.0)
        self.assertTrue(bool(cf_m1.all()))
        self.assertTrue(bool((r_cf1[:, 0] >= 0.0).all()))
        self.assertTrue(bool((r_cf1[:, 1] >= 0.0).all()))
        self.assertTrue(bool((r_cf1[:, 4] >= 1.0 / 30.0 - 1e-6).all()))
        self.assertTrue(bool((r_cf1[:, 4] <= 1.0 + 1e-6).all()))
        # Exact mp relations matching write_arb_mp_scalars in lview.rs
        self.assertLess(float((r_cf1[:, 15] - (r_cf1[:, 14] - r_cf1[:, 13])).abs().max()), 1e-6)
        p_me_cf = torch.round(r_cf1[:, 13] * 3.0)
        p_op_cf = torch.round(r_cf1[:, 14] * 3.0)
        self.assertTrue(torch.equal(r_cf1[:, 16], (p_me_cf > 1.0).float()))
        self.assertTrue(torch.equal(r_cf1[:, 17], (p_op_cf > 1.0).float()))
        # Exact nw_diff delta & canonicalize_rscal_global invariance
        dr0 = r_cf1[:, 0] - rscal[:, 0]
        dr1 = r_cf1[:, 1] - rscal[:, 1]
        self.assertLess(float((r_cf1[:, 5] - (rscal[:, 5] + 0.5 * (dr0 - dr1))).abs().max()), 1e-6)
        canon_orig = GN.canonicalize_rscal_global(rscal, strip_money_from_nw=True)
        canon_cf = GN.canonicalize_rscal_global(r_cf1, strip_money_from_nw=True)
        self.assertTrue(torch.equal(canon_cf[:, untouched_idx], canon_orig[:, untouched_idx]))
        self.assertTrue(torch.equal(canon_cf[:, list(GN.GLOBAL_RSCAL_IDX)], canon_orig[:, list(GN.GLOBAL_RSCAL_IDX)]))
        self.assertLess(float((canon_cf[:, 5] - canon_orig[:, 5]).abs().max()), 5e-7)
        self.assertTrue(torch.equal(torch.round(canon_cf[:, 5] * 20.0), torch.round(canon_orig[:, 5] * 20.0)))
        self.assertTrue(torch.equal(r_cf1[:, untouched_idx], rscal[:, untouched_idx]))

        # 3. T2 counterfactual (`nscal` 1:1 with spent money n0 <= r0 & opp rebates n1 >= r1)
        nscal = rscal.clone()
        spent = torch.minimum(m0, torch.randint(0, 12, (B,)).float())
        reb = torch.randint(0, 6, (B,)).float()
        n_m0 = m0 - spent
        n_m1 = m1 + reb
        n_board_nw = board_nw + spent - reb
        nscal[:, 0] = n_m0 / 10.0
        nscal[:, 1] = n_m1 / 10.0
        nscal[:, 5] = (n_board_nw + n_m0 - n_m1) / 20.0
        r_cf2, n_cf2, _ = GN.perturb_global_scalars_cf(rscal, nscal=nscal, generator=g, p_cf=1.0)
        self.assertTrue(bool((r_cf2[:, 0] >= 0.0).all()))
        self.assertTrue(bool((r_cf2[:, 1] >= 0.0).all()))
        self.assertTrue(bool((n_cf2[:, 0] >= 0.0).all()))
        self.assertTrue(bool((n_cf2[:, 1] >= 0.0).all()))
        # Exact same money deltas applied to rscal and nscal (no saturating_sub clipping!)
        self.assertLess(float(((n_cf2[:, 0] - nscal[:, 0]) - (r_cf2[:, 0] - rscal[:, 0])).abs().max()), 1e-6)
        self.assertLess(float(((n_cf2[:, 1] - nscal[:, 1]) - (r_cf2[:, 1] - rscal[:, 1])).abs().max()), 1e-6)
        self.assertLess(float(((n_cf2[:, 5] - nscal[:, 5]) - (r_cf2[:, 5] - rscal[:, 5])).abs().max()), 1e-6)
        self.assertTrue(torch.equal(n_cf2[:, 4], r_cf2[:, 4]))
        self.assertTrue(torch.equal(n_cf2[:, 13:18], r_cf2[:, 13:18]))
        self.assertTrue(torch.equal(n_cf2[:, untouched_idx], nscal[:, untouched_idx]))
        # Canonicalized root still invariant
        canon_cf2 = GN.canonicalize_rscal_global(r_cf2, strip_money_from_nw=True)
        self.assertLess(float((canon_cf2 - canon_orig).abs().max()), 5e-7)

        # 4. T1E counterfactual (`nscal` with `grp`, including children spending all money n0==0)
        G = 16
        rscal_e = rscal[:G].clone()
        rscal_e[:, 0] = torch.randint(4, 15, (G,)).float() / 10.0
        rscal_e[:, 5] = (board_nw[:G] + torch.round(rscal_e[:, 0] * 10.0) - torch.round(rscal_e[:, 1] * 10.0)) / 20.0
        nscal_rows, grp_rows = [], []
        for gi in range(G):
            m0_g = int(round(float(rscal_e[gi, 0]) * 10.0))
            m1_g = int(round(float(rscal_e[gi, 1]) * 10.0))
            # 6 children per group: one spends all money (n0=0), others spend 0..m0_g
            spends = [m0_g, max(0, m0_g - 1), max(0, m0_g - 2), max(0, m0_g - 3), 1, 0]
            for sp in spends:
                row = rscal_e[gi].clone()
                nm0 = float(m0_g - sp)
                nm1 = float(m1_g + (sp % 3))
                row[0] = nm0 / 10.0
                row[1] = nm1 / 10.0
                row[5] = (board_nw[gi] + nm0 - nm1) / 20.0
                nscal_rows.append(row)
                grp_rows.append(gi)
        nscal_e = torch.stack(nscal_rows, dim=0)
        grp_e = torch.tensor(grp_rows, dtype=torch.long)
        r_cfe, n_cfe, _, keep = GN.perturb_global_scalars_cf(rscal_e, nscal=nscal_e, grp=grp_e, generator=g, p_cf=1.0)
        for gi in range(G):
            self.assertGreaterEqual(int(keep[grp_e == gi].sum()), 2, f"T1E group {gi} must keep >= 2 affordable kids")
        kept_grp = grp_e[keep]
        self.assertTrue(bool((n_cfe[keep, 0] >= 0.0).all()))
        self.assertTrue(bool((n_cfe[keep, 1] >= 0.0).all()))
        self.assertLess(
            float(((n_cfe[keep, 0] - nscal_e[keep, 0]) - (r_cfe[kept_grp, 0] - rscal_e[kept_grp, 0])).abs().max()),
            1e-6,
        )
        self.assertLess(
            float(((n_cfe[keep, 5] - nscal_e[keep, 5]) - (r_cfe[kept_grp, 5] - rscal_e[kept_grp, 5])).abs().max()),
            1e-6,
        )
        self.assertTrue(torch.equal(n_cfe[keep, 4], r_cfe[kept_grp, 4]))
        self.assertTrue(torch.equal(n_cfe[keep, 13:18], r_cfe[kept_grp, 13:18]))
        # Shift invariance of _energy_cf_delta_loss
        e_so = torch.randn(int(keep.sum()))
        e_sc = torch.randn(int(keep.sum()))
        e_to = torch.randn(int(keep.sum()))
        e_tc = torch.randn(int(keep.sum()))
        l0 = GN._energy_cf_delta_loss(e_so, e_sc, e_to, e_tc, kept_grp, G)
        l1 = GN._energy_cf_delta_loss(e_so + 7.5, e_sc - 13.2, e_to + 4.1, e_tc + 9.9, kept_grp, G)
        self.assertLess(float((l0 - l1).abs()), 1e-5)

        # 5. p_score_perturb=0.0 leaves multi-point score scalars rscal/nscal[13:18] bit-exact untouched
        r_cf_ns, n_cf_ns, _ = GN.perturb_global_scalars_cf(
            rscal, nscal=nscal, generator=g, p_cf=1.0, p_score_perturb=0.0
        )
        self.assertTrue(torch.equal(r_cf_ns[:, 13:18], rscal[:, 13:18]))
        self.assertTrue(torch.equal(n_cf_ns[:, 13:18], nscal[:, 13:18]))
        self.assertGreater(float((r_cf_ns[:, 0] - rscal[:, 0]).abs().max()), 0.0)

        # 6. Holdout chunking OOM guard verification: no 2048 chunk left in holdout()
        src = inspect.getsource(GN.run_split_global_rl_train)
        self.assertNotIn("range(0, len(ho), 2048)", src)
        self.assertNotIn("range(0, len(ho1), 2048)", src)
        self.assertIn("range(0, len(ho), 512)", src)
        self.assertIn("range(0, len(ho1), 512)", src)
        self.assertIn("torch.cuda.empty_cache()", src)

    def test_13_s_era_defaults_and_pairwise_ver_in_rl(self):
        """Verify canonical `S_ERA_LEARN_DEFAULTS` (board10_spells aab0502):
        1. `parse_learner_args` defaults to `--preset s-era` and populates EVERY canonical key.
        2. `--preset legacy` restores pre-s-era defaults, `--no-...` / explicit flags override
           individual keys, `--distill-teacher` preserves `energy_weight=1.0`, and `--ema-decay`
           auto-disables preset SWA cleanly.
        3. `_split_global_energy_loss_arb(..., detach_body=True)` executes `pairwise_ver` +
           `within_fate` + `pair_rel` + `var_l2` with ZERO grad into `t0/trunk/t2.blocks/post_film`
           and strictly non-zero grad into `t2.ehead`.
        4. Bare CLI `minions_lattice_learner.py --arb-roster --spells-enabled --t1-split-global
           --generaling` (with NO extra energy/outcome/SWA/opt flags!) executes
           `run_split_global_rl_train` with full `S_ERA_LEARN_DEFAULTS` active (including
           `pairwise_ver`, `energy_detach`, `within_fate`, `swa_start=0.5`, `opt_warm_schedule=cosine`,
           `freeze_bn=True`) and warm-loads `opt.pt` on g2 with `warm_cosine`!"""
        import glob as _glob
        import json
        import subprocess

        expected_s_era = {
            "outcome_weight": 0.2,
            "outcome_discount": True,
            "t1_visit_n0": 16.0,
            "t1_int_min_visits": 16,
            "energy_weight": 0.2,
            "energy_arch": "conv3x3_pool",
            "energy_target": "pairwise_ver",
            "energy_tau": 0.05,
            "energy_min_group_visits": 150,
            "energy_chunk_kids": 4096,
            "energy_strat_top": 32,
            "energy_pair_rel": True,
            "energy_batch": 128,
            "energy_var_l2": 5e-3,
            "energy_within_fate_weight": 0.1,
            "energy_within_fate_dq": 0.015,
            "energy_wf_min_visits": 4,
            "energy_detach": True,
            "energy_max_gens": 4,
            "t2_per_record_norm": True,
            "t2_stage_weights": "1.0,1.0,1.0",
            "swa_start": 0.5,
            "adam_no_decay_1d": True,
            "opt_warm_schedule": "cosine",
            "value_loss": "mse",
            "freeze_bn": True,
            "hash_holdout": True,
            "holdout_energy_max": 512,
            "t1_split_world": True,
            "t1_node": True,
            "gpool": True,
            "gpool_se": True,
            "kid_move_gather": True,
            "lview": True,
            "lview_v2": True,
            "norm": "bn",
            "t1_batch": 512,
            "batch": 512,
            "lr": 1.5e-4,
        }
        self.assertEqual(L.S_ERA_LEARN_DEFAULTS, expected_s_era)

        # 1. Implicit preset scoping:
        #    - --arb-roster + (--spells-enabled | --t1-split-global | --generaling) -> s-era (all 39 keys)
        #    - bare non-spells legacy call -> legacy (protects pre-spells scripts)
        #    - explicit --preset s-era / --preset legacy always wins
        a_def = L.parse_learner_args(["--arb-roster", "--spells-enabled", "--out", "/tmp/unused_sera"])
        self.assertEqual(a_def.preset, "s-era")
        for k, v in expected_s_era.items():
            self.assertEqual(getattr(a_def, k), v, f"default s-era mismatch on {k}")

        a_sg = L.parse_learner_args(["--arb-roster", "--t1-split-global", "--generaling", "--out", "/tmp/unused_sg"])
        self.assertEqual(a_sg.preset, "s-era")
        for k, v in expected_s_era.items():
            self.assertEqual(getattr(a_sg, k), v, f"split-global s-era mismatch on {k}")

        a_pre = L.parse_learner_args(["--out", "/tmp/unused_pre_spells"])
        self.assertEqual(a_pre.preset, "legacy")
        for k, v in L.LEGACY_LEARN_DEFAULTS.items():
            self.assertEqual(getattr(a_pre, k), v, f"implicit legacy mismatch on {k}")

        # 2. Explicit legacy opt-out, BooleanOptionalAction overrides, and safety guards
        a_leg = L.parse_learner_args([
            "--arb-roster", "--spells-enabled", "--preset", "legacy", "--out", "/tmp/unused_leg"
        ])
        self.assertEqual(a_leg.preset, "legacy")
        for k, v in L.LEGACY_LEARN_DEFAULTS.items():
            self.assertEqual(getattr(a_leg, k), v, f"legacy mismatch on {k}")

        a_ovr = L.parse_learner_args([
            "--arb-roster", "--spells-enabled", "--out", "/tmp/unused_ovr",
            "--no-energy-detach", "--no-freeze-bn", "--no-outcome-discount",
            "--no-t1-split-world", "--no-hash-holdout", "--no-adam-no-decay-1d",
            "--energy-target", "visits", "--energy-min-group-visits", "0", "--lr", "3e-4",
        ])
        self.assertFalse(a_ovr.energy_detach)
        self.assertFalse(a_ovr.freeze_bn)
        self.assertFalse(a_ovr.outcome_discount)
        self.assertFalse(a_ovr.t1_split_world)
        self.assertFalse(a_ovr.hash_holdout)
        self.assertFalse(a_ovr.adam_no_decay_1d)
        self.assertEqual(a_ovr.energy_target, "visits")
        self.assertEqual(a_ovr.energy_min_group_visits, 0)
        self.assertAlmostEqual(a_ovr.lr, 3e-4)
        # Un-overridden keys stay at s-era defaults
        self.assertAlmostEqual(a_ovr.outcome_weight, 0.2)
        self.assertAlmostEqual(a_ovr.swa_start, 0.5)

        # Checkpoint --norm preservation & explicit --bn-recal / --bn-momentum -> freeze_bn=False
        a_ckpt_norm = L.parse_learner_args([
            "--arb-roster", "--spells-enabled", "--init", "/tmp/ckpt/t2.pt", "--out", "/tmp/unused_norm"
        ])
        self.assertIsNone(a_ckpt_norm.norm)
        a_bnr = L.parse_learner_args([
            "--arb-roster", "--spells-enabled", "--bn-recal", "2", "--out", "/tmp/unused_bnr"
        ])
        self.assertFalse(a_bnr.freeze_bn)
        a_bnm = L.parse_learner_args([
            "--arb-roster", "--spells-enabled", "--bn-momentum", "0.02", "--out", "/tmp/unused_bnm"
        ])
        self.assertFalse(a_bnm.freeze_bn)

        a_dist = L.parse_learner_args([
            "--arb-roster", "--spells-enabled", "--t1-split-global",
            "--out", "/tmp/unused_dist", "--distill-teacher", "/tmp/teacher"
        ])
        self.assertAlmostEqual(a_dist.energy_weight, 1.0)
        a_dist_ew = L.parse_learner_args([
            "--arb-roster", "--spells-enabled", "--t1-split-global",
            "--out", "/tmp/unused_dist2", "--distill-teacher", "/tmp/teacher", "--energy-weight", "0.4"
        ])
        self.assertAlmostEqual(a_dist_ew.energy_weight, 0.4)

        a_ema = L.parse_learner_args([
            "--arb-roster", "--spells-enabled", "--out", "/tmp/unused_ema", "--ema-decay", "0.99"
        ])
        self.assertAlmostEqual(a_ema.swa_start, 0.0)

        # 3 & 4. Direct energy_detach gradient isolation + bare CLI end-to-end RL test
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fh_dir = os.path.join(repo_root, "data/models/minions/board10_spells/fixed_holdout")
        if not os.path.isdir(fh_dir):
            self.skipTest("board10_spells/fixed_holdout not present")

        with tempfile.TemporaryDirectory(prefix="s_era_rl_") as td:
            data_dir = os.path.join(td, "data")
            for sub in ("t1", "t2", "t1e"):
                os.makedirs(os.path.join(data_dir, sub), exist_ok=True)
                bins = sorted(_glob.glob(os.path.join(fh_dir, sub, "chunk_*.bin")))
                self.assertTrue(len(bins) > 0, f"missing {sub} chunk in {fh_dir}")
                stem = os.path.basename(bins[0])[:-4]
                for src_p in sorted(_glob.glob(os.path.join(fh_dir, sub, stem + ".*"))):
                    os.symlink(src_p, os.path.join(data_dir, sub, os.path.basename(src_p)))

            # Minimal MLG1/MLG2/MLBD so --generaling joint path also runs
            rng = np.random.default_rng(1313)
            r1 = np.zeros(12, dtype=GN.MLG1_DTYPE)
            r1["game_id"] = np.repeat(np.arange(1, 5, dtype=np.uint64), 3)
            r1["num_boards"] = 1
            r1["visits"] = 24
            r1["search_q"] = rng.uniform(0.2, 0.8, size=12).astype(np.float32)
            r1["outcome"] = 0.5
            r1["t1_world_v"] = 0.5
            r1["tech_slots"] = rng.uniform(-1.0, 1.0, size=(12, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float32)
            r1["gen_scal"] = rng.uniform(-1.0, 1.0, size=(12, GN.GEN_SCAL_DIM)).astype(np.float32)
            r1["board_mask"][:, 0] = 1.0
            r1["pool_h128"] = rng.uniform(0.0, 1.0, size=(12, GN.B_MAX, 256)).astype(np.float32)
            r1["hand_b"] = rng.integers(0, 3, size=(12, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(data_dir, "gen_t1", "chunk_0000.bin"), GN.MLG1_MAGIC, r1)

            # 3. Direct check: detach_body=True + full s-era pairwise_ver + within_fate + pair_rel + var_l2
            t0, net1, trunk, t2, cfg = _build_tiny_spell_models(seed=1313)
            bundle = GN.GeneralingBundle(ch_t2=int(t2.ch), trunk_ch=int(net1.ch), spell_enc_init=t2.spell_enc)
            adapter = GN.SplitGlobalT2Adapter(t2)
            bank = L.RosterBank(d_unit=cfg["d_unit"])
            es, _, _ = L.ArbESet.from_dirs([data_dir], bank, torch.device("cpu"), min_visits=150, n_scalars=cfg["n_global_scalars"])
            bank.to_device(torch.device("cpu"))
            self.assertGreater(es.n, 0, "expected >=1 t1e group with visits >= 150")
            saved_et = dict(L.ENERGY_TARGET)
            try:
                L.ENERGY_TARGET.update(
                    kind="pairwise_ver",
                    tau=0.05,
                    rng=np.random.default_rng(1313),
                    strat_top=32,
                    pair_rel=True,
                    l2=0.0,
                    var_l2=5e-3,
                    within_fate_weight=0.1,
                    within_fate_dq=0.015,
                    within_fate_min_visits=4,
                    v0_distill_weight=0.0,
                    v0_tau=0.05,
                )
                for m in (t0, trunk, t2, bundle):
                    m.zero_grad(set_to_none=True)
                le, _ = GN._split_global_energy_loss_arb(
                    t0, trunk, adapter, bundle.post_film, es,
                    torch.arange(min(4, es.n), dtype=torch.long),
                    grad_trunk=True, max_kids=4096, backward_scale=0.2,
                    detach_body=True,
                )
                self.assertTrue(torch.isfinite(le) and float(le) > 0.0)
                # Body/trunk/post_film MUST have zero energy gradient; ehead MUST have non-zero grad!
                self.assertIsNone(net1.blocks[0].c1.weight.grad)
                self.assertIsNone(t2.blocks[0].c1.weight.grad)
                self.assertIsNone(bundle.post_film.film_proj.weight.grad)
                ehead_grad_max = max(
                    float(p.grad.abs().max()) for p in t2.ehead.parameters() if p.grad is not None
                )
                self.assertGreater(ehead_grad_max, 0.0)
            finally:
                L.ENERGY_TARGET.clear()
                L.ENERGY_TARGET.update(saved_et)

            # Save tiny seed checkpoint to run bare CLI without ANY extra energy/outcome/SWA/opt flags!
            seed_dir = os.path.join(td, "seed")
            out_g1 = os.path.join(td, "out_g1")
            out_g2 = os.path.join(td, "out_g2")
            GN.export_split_global_checkpoint(t0, trunk, t2, bundle, seed_dir, pos_value=False, fp16_io=True)
            bn_crc_seed = L._bn_stats_crc(net1, t2, t0, bundle)

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["MINIONS_N"] = "10"

            def _run_bare_cli(prev_dir, out_dir, use_opt=False):
                cmd = [
                    sys.executable,
                    os.path.join(repo_root, "python/minions_lattice_learner.py"),
                    "--data", data_dir,
                    "--arb-roster", "--spells-enabled", "--t1-split-global", "--generaling",
                    "--t0", os.path.join(prev_dir, "t0.pt"),
                    "--t1", os.path.join(prev_dir, "net.pt"), "--t1-arch", "pos:128x2",
                    "--init", os.path.join(prev_dir, "t2.pt"), "--arch", "48x2",
                    "--gen-init", os.path.join(prev_dir, "gen.pt"),
                    "--out", out_dir,
                    # Only tiny batch/epochs for fast CPU test; NO energy/outcome/SWA/opt/BN/holdout flags!
                    "--epochs", "0.02", "--batch", "8", "--t1-batch", "8", "--energy-batch", "4",
                    "--skip-holdout-before", "--min-prior-share", "0.0", "--seed", "13",
                ]
                if use_opt:
                    cmd.extend(["--opt-init", os.path.join(prev_dir, "opt.pt")])
                cp = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertEqual(cp.returncode, 0, f"bare s-era CLI failed:\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")
                return cp

            cp1 = _run_bare_cli(seed_dir, out_g1, use_opt=False)
            self.assertIn("learner preset: s-era", cp1.stdout)
            self.assertIn("swa (split-global): swapped uniform average", cp1.stdout)
            with open(os.path.join(out_g1, "meta.json")) as f:
                m1 = json.load(f)
            self.assertEqual(m1["preset"], "s-era")
            self.assertEqual(m1["energy_target"], "pairwise_ver")
            self.assertAlmostEqual(m1["energy_weight"], 0.2)
            self.assertAlmostEqual(m1["energy_tau"], 0.05)
            self.assertEqual(m1["energy_min_group_visits"], 150)
            self.assertEqual(m1["energy_chunk_kids"], 4096)
            self.assertEqual(m1["energy_strat_top"], 32)
            self.assertTrue(m1["energy_pair_rel"])
            self.assertAlmostEqual(m1["energy_var_l2"], 5e-3)
            self.assertAlmostEqual(m1["energy_within_fate_weight"], 0.1)
            self.assertAlmostEqual(m1["energy_within_fate_dq"], 0.015)
            self.assertEqual(m1["energy_wf_min_visits"], 4)
            self.assertTrue(m1["energy_detach"])
            self.assertEqual(m1["energy_max_gens"], 4)
            self.assertAlmostEqual(m1["outcome_weight"], 0.2)
            self.assertTrue(m1["outcome_discount"])
            self.assertAlmostEqual(m1["t1_visit_n0"], 16.0)
            self.assertEqual(m1["t1_int_min_visits"], 16)
            self.assertTrue(m1["t2_per_record_norm"])
            self.assertEqual(m1["t2_stage_weights"], [1.0, 1.0, 1.0, 1.0])
            self.assertAlmostEqual(m1["swa_start"], 0.5)
            self.assertTrue(m1["adam_no_decay_1d"])
            self.assertEqual(m1["opt_warm_schedule"], "cosine")
            self.assertEqual(m1["value_loss"], "mse")
            self.assertTrue(m1["freeze_bn"])
            self.assertTrue(m1["hash_holdout"])
            self.assertEqual(m1["holdout_energy_max"], 512)
            self.assertAlmostEqual(m1["lr"], 1.5e-4)
            self.assertEqual(m1["bn_stats_crc"], bn_crc_seed)

            # g2 with --opt-init MUST warm-load AdamW with warm_cosine schedule!
            cp2 = _run_bare_cli(out_g1, out_g2, use_opt=True)
            self.assertIn("[opt-init] loaded warm AdamW state", cp2.stdout)
            with open(os.path.join(out_g2, "meta.json")) as f:
                m2 = json.load(f)
            self.assertTrue(m2["opt_warm_loaded"])
            self.assertEqual(m2["opt_schedule"], "warm_cosine")
            self.assertEqual(m2["bn_stats_crc"], bn_crc_seed)

    def test_14_mixed_full_and_gen_only_aux_data(self):
        """Mixed `[full_dir, gen_only_dir]` training: `gen_only_dir` has ONLY `gen_t1/gen_t2/board_ebm`
        + `GEN_ONLY_DATA` (zero `t1/t2/t1e`) and MUST load cleanly with `.gctx` sidecars on `full_dir`,
        never dilute board targets, scale `GenCore`/`BoardEbm` batch sizes for larger `genaux` volume,
        and handle `fixed_holdout` energy min_visits fallback cleanly."""
        import glob as _glob
        import json
        import struct
        import subprocess

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fh_dir = os.path.join(repo_root, "data/models/minions/board10_spells/fixed_holdout")
        if not os.path.isdir(fh_dir):
            self.skipTest("board10_spells/fixed_holdout not present")

        def _make_gen_chunks(target_dir, n_g1, gid_offset, seed):
            rng = np.random.default_rng(seed)
            gids = np.arange(gid_offset, gid_offset + n_g1, dtype=np.uint64)
            r1 = np.zeros(n_g1, dtype=GN.MLG1_DTYPE)
            r1["game_id"] = gids
            r1["num_boards"] = 1
            r1["visits"] = 32
            r1["search_q"] = rng.uniform(0.2, 0.8, size=n_g1).astype(np.float32)
            r1["outcome"] = rng.choice([-1.0, 0.0, 1.0], size=n_g1).astype(np.float32)
            r1["t1_world_v"] = rng.uniform(0.2, 0.8, size=n_g1).astype(np.float32)
            r1["tech_slots"] = rng.uniform(-1.0, 1.0, size=(n_g1, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float32)
            r1["gen_scal"] = rng.uniform(-1.0, 1.0, size=(n_g1, GN.GEN_SCAL_DIM)).astype(np.float32)
            r1["board_mask"][:, 0] = 1.0
            r1["pool_h128"] = rng.uniform(0.0, 1.0, size=(n_g1, GN.B_MAX, 256)).astype(np.float32)
            r1["hand_b"] = rng.integers(0, 3, size=(n_g1, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(target_dir, "gen_t1", "chunk_000000.bin"), GN.MLG1_MAGIC, r1)

            # 2 MLG2 siblings per MLG1 root
            r2 = np.zeros(n_g1 * 2, dtype=GN.MLG2_DTYPE)
            r2["game_id"] = np.repeat(gids, 2)
            r2["root_id"] = np.repeat(np.arange(n_g1, dtype=np.uint32), 2)
            r2["visits"] = rng.integers(4, 24, size=n_g1 * 2).astype(np.uint32)
            r2["multi_ply_q"] = rng.uniform(0.2, 0.8, size=n_g1 * 2).astype(np.float32)
            r2["cand_delta"] = rng.uniform(-1.0, 1.0, size=(n_g1 * 2, GN.CAND_DELTA_DIM)).astype(np.float32)
            GN.write_gen_chunk(os.path.join(target_dir, "gen_t2", "chunk_000000.bin"), GN.MLG2_MAGIC, r2)

            # 3 MLBD rows per MLG1 root
            n_bd = n_g1 * 3
            rbd = np.zeros(n_bd, dtype=GN.MLBD_DTYPE)
            rbd["game_id"] = np.repeat(gids, 3)
            rbd["regime_c"] = rng.integers(0, GN.NUM_REGIMES, size=n_bd, dtype=np.uint8)
            rbd["is_pos"] = (np.arange(n_bd) % 2).astype(np.uint8)
            rbd["visits"] = rng.integers(1, 16, size=n_bd).astype(np.uint32)
            rbd["m_b_adj"] = rng.integers(0, 12, size=n_bd, dtype=np.uint16)
            rbd["inc_me"] = rng.integers(0, 8, size=n_bd, dtype=np.uint16)
            rbd["reb_opp"] = rng.integers(0, 6, size=n_bd, dtype=np.uint16)
            rbd["m_eff_rem"] = rng.integers(4, 20, size=n_bd, dtype=np.uint16)
            rbd["q_sink"] = rng.uniform(0.2, 0.8, size=n_bd).astype(np.float32)
            rbd["pool_h128"] = rng.uniform(0.0, 1.0, size=(n_bd, 256)).astype(np.float32)
            rbd["hand_b"] = rng.integers(0, 3, size=(n_bd, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            rbd["tech_ctx"] = rng.uniform(-1.0, 1.0, size=(n_bd, GN.D_EMB)).astype(np.float32)
            rbd["next_pool_h128"] = rng.uniform(0.0, 1.0, size=(n_bd, 256)).astype(np.float32)
            rbd["next_hand_b"] = rng.integers(0, 3, size=(n_bd, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(target_dir, "board_ebm", "chunk_000000.bin"), GN.MLBD_MAGIC, rbd)

        def _attach_gctx(dir_path, sub, bin_path):
            with open(bin_path, "rb") as f:
                mg, _ver, cnt, rec_b = struct.unpack("<4sIII", f.read(16))
            if sub == "t1e":
                mm = np.memmap(bin_path, dtype=np.uint8, mode="r", offset=16, shape=(cnt, rec_b))
                n_gc = int((mm[:, 0] == 0).sum())
            else:
                n_gc = int(cnt)
            gc = np.zeros(n_gc, dtype=GN.MLGC_DTYPE)
            GN.write_gen_chunk(bin_path[:-4] + ".gctx", GN.MLGC_MAGIC, gc)

        with tempfile.TemporaryDirectory(prefix="mixed_gen_only_aux_") as td:
            full_dir = os.path.join(td, "g1")
            aux_dir = os.path.join(td, "g1_genaux")
            os.makedirs(full_dir, exist_ok=True)
            os.makedirs(aux_dir, exist_ok=True)

            for sub in ("t1", "t2", "t1e"):
                os.makedirs(os.path.join(full_dir, sub), exist_ok=True)
                bins = sorted(_glob.glob(os.path.join(fh_dir, sub, "chunk_*.bin")))
                self.assertTrue(len(bins) > 0, f"missing {sub} chunk in {fh_dir}")
                stem = os.path.basename(bins[0])[:-4]
                for src_p in sorted(_glob.glob(os.path.join(fh_dir, sub, stem + ".*"))):
                    os.symlink(src_p, os.path.join(full_dir, sub, os.path.basename(src_p)))
                _attach_gctx(full_dir, sub, os.path.join(full_dir, sub, stem + ".bin"))

            _make_gen_chunks(full_dir, n_g1=40, gid_offset=1000, seed=1401)
            # gen_only_dir has 10x more generaling records and ZERO t1/t2/t1e subdirs!
            _make_gen_chunks(aux_dir, n_g1=400, gid_offset=50000, seed=1402)
            with open(os.path.join(aux_dir, "GEN_ONLY_DATA"), "wb") as f:
                f.write(b"")

            # Verify read_gctx_for_chunks and select_energy_dirs handle mixed [full_dir, aux_dir] cleanly
            self.assertIsNotNone(GN.read_gctx_for_chunks([full_dir, aux_dir], "t1"))
            self.assertIsNotNone(GN.read_gctx_for_chunks([full_dir, aux_dir], "t2"))
            e_sel, _ = L.select_energy_dirs([full_dir, aux_dir], max_gens=1)
            self.assertEqual(e_sel, [full_dir], "gen_only_dir must never displace full_dir from energy_max_gens")

            t0, net1, trunk, t2, _ = _build_tiny_spell_models(seed=1414)
            bundle = GN.GeneralingBundle(ch_t2=int(t2.ch), trunk_ch=int(net1.ch), spell_enc_init=t2.spell_enc)
            seed_dir = os.path.join(td, "seed")
            out_dir = os.path.join(td, "out")
            GN.export_split_global_checkpoint(t0, trunk, t2, bundle, seed_dir, pos_value=False, fp16_io=True)
            bn_crc_seed = L._bn_stats_crc(net1, t2, t0, bundle)

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["MINIONS_N"] = "10"
            cmd = [
                sys.executable,
                os.path.join(repo_root, "python/minions_lattice_learner.py"),
                "--data", full_dir, aux_dir,
                "--fixed-holdout-dir", full_dir,
                "--arb-roster", "--spells-enabled", "--t1-split-global", "--generaling",
                "--t0", os.path.join(seed_dir, "t0.pt"),
                "--t1", os.path.join(seed_dir, "net.pt"), "--t1-arch", "pos:128x2",
                "--init", os.path.join(seed_dir, "t2.pt"), "--arch", "48x2",
                "--gen-init", os.path.join(seed_dir, "gen.pt"),
                "--out", out_dir,
                # Small board batch (base g_bs_base=16) + 1320 MLBD / 440 MLG1 rows forces genaux scaling
                "--epochs", "0.04", "--batch", "32", "--t1-batch", "16", "--energy-batch", "4",
                "--energy-min-group-visits", "150",
                "--skip-holdout-before", "--min-prior-share", "0.0", "--seed", "14",
            ]
            cp = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, f"mixed full+genaux CLI failed:\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")
            self.assertIn("MLGC v1 .gctx sidecars loaded:", cp.stdout)
            self.assertIn("gen_batches (scaled to", cp.stdout)
            with open(os.path.join(out_dir, "meta.json")) as f:
                meta = json.load(f)
            self.assertTrue(meta["gctx_enabled"])
            self.assertEqual(meta["generaling_files"]["mlg1_files"], 2)
            self.assertEqual(meta["generaling_files"]["mlg2_files"], 2)
            self.assertEqual(meta["generaling_files"]["mlbd_files"], 2)
            # Scaled batches must exceed tiny base (16 / 4 / 16) to visit genaux volume!
            plan = meta["gen_batch_plan"]
            self.assertGreater(plan["mlg1"], 16, f"expected scaled mlg1 batch > 16, got {plan}")
            self.assertGreater(plan["mlg2_groups"], 4, f"expected scaled mlg2_groups > 4, got {plan}")
            self.assertGreater(plan["mlbd"], 16, f"expected scaled mlbd batch > 16, got {plan}")
            self.assertEqual(meta["bn_stats_crc"], bn_crc_seed)
            self.assertAlmostEqual(meta["trunk_lr_scale"], 1.0)
            self.assertFalse(meta["freeze_trunk"])
            self.assertAlmostEqual(meta["gen_e_var_l2"], 5e-3)
            self.assertIn("gen_t1_mse", meta["holdout"])
            self.assertIn("gen_t2_energy", meta["holdout"])
            self.assertIn("gen_e_sd", meta["holdout"])
            self.assertTrue(math.isfinite(meta["holdout"]["gen_e_sd"]) and meta["holdout"]["gen_e_sd"] >= 0.0)
            self.assertIn("gen_e_sd", meta["fixed_holdout"])
            self.assertTrue(math.isfinite(meta["fixed_holdout"]["gen_e_sd"]) and meta["fixed_holdout"]["gen_e_sd"] >= 0.0)
            self.assertIn("ebm_cdf", meta["holdout"])

    def test_15_outcome_value_discounted_turn_cap_parity(self):
        """P0 parity: `L.outcome_value_discounted` + `L.infer_t1_turn_cap` must match Rust
        `StepState::terminal_value` (`crates/games/minions/src/steps.rs:6897-6913`) EXACTLY across
        `turn_cap = 30, 50, 120, 240, 360` (plus legacy `turn_cap = 0 -> 30`), wins/losses/draws/unknown,
        early turns (`rem >= 30 -> 1.0 / 0.0 / 0.5`), and final-30-turn endgame (`rem < 30`)."""

        def rust_terminal_value(end_turn, turn_cap, code2):
            if code2 == 0:
                return 0.0
            cap = 30 if turn_cap <= 0 else int(turn_cap)
            rem = max(cap - int(end_turn), 0)
            elapsed_frac = float(max(30 - min(rem, 30), 0)) / 30.0
            margin = 0.5 * (1.0 - 0.5 * elapsed_frac)
            sign = 1.0 if code2 == 3 else (-1.0 if code2 == 1 else 0.0)
            return float(np.float32(0.5 + margin * sign))

        def make_oc(code2, turn, end_turn):
            if code2 == 0:
                return 0
            return int(code2) | (max(int(end_turn) - int(turn), 0) << 2)

        # 1. Exhaustive sweep across turn_cap in {0, 30, 50, 120, 240, 360} and all outcome codes
        cases = []
        for cap in (0, 30, 50, 120, 240, 360):
            eff_cap = 30 if cap == 0 else cap
            probe_ends = sorted({
                0, 1, 10, 15, 29, 30, 50,
                max(0, eff_cap - 70),
                max(0, eff_cap - 31),
                max(0, eff_cap - 30),
                max(0, eff_cap - 29),
                max(0, eff_cap - 15),
                max(0, eff_cap - 1),
                eff_cap,
                eff_cap + 5,
            })
            for end_t in probe_ends:
                turn = min(end_t, max(0, end_t - 7))
                for code2 in (0, 1, 2, 3):
                    cases.append((cap, turn, end_t, code2))

        r_all = np.zeros(len(cases), dtype=L.MSTA_DTYPE_S50)
        caps_arr = np.empty(len(cases), dtype=np.int32)
        exp_z = np.empty(len(cases), dtype=np.float32)
        exp_k = np.empty(len(cases), dtype=bool)
        for i, (cap, turn, end_t, code2) in enumerate(cases):
            r_all[i]["turn"] = turn
            r_all[i]["outcome"] = make_oc(code2, turn, end_t)
            caps_arr[i] = cap
            exp_z[i] = rust_terminal_value(end_t, cap, code2)
            exp_k[i] = (code2 != 0)

        z_got, k_got = L.outcome_value_discounted(r_all, turn_cap=caps_arr)
        self.assertTrue(np.array_equal(k_got, exp_k))
        self.assertLess(float(np.max(np.abs(z_got - exp_z))), 1e-6)

        # Spot-check canonical Generaling bug case: turn_cap=120, win/loss at turn 50 (rem=70) -> 1.00 / 0.00!
        r_spot = np.zeros(4, dtype=L.MSTA_DTYPE_S50)
        r_spot["turn"] = [10, 10, 10, 10]
        r_spot["outcome"] = [make_oc(3, 10, 50), make_oc(1, 10, 50), make_oc(2, 10, 50), make_oc(3, 10, 105)]
        z_spot, k_spot = L.outcome_value_discounted(r_spot, turn_cap=120)
        self.assertTrue(bool(k_spot.all()))
        self.assertAlmostEqual(float(z_spot[0]), 1.0, places=6)
        self.assertAlmostEqual(float(z_spot[1]), 0.0, places=6)
        self.assertAlmostEqual(float(z_spot[2]), 0.5, places=6)
        self.assertAlmostEqual(float(z_spot[3]), 0.875, places=6)  # rem=15 -> 0.5 + 0.375

        # 2. Automatic `infer_t1_turn_cap` with `GctxSidecar` (`p2w in {1, 2, 3}` -> 120, 240, 360 + clamped reset)
        gen_rows = [
            # (p2w, actual_cap, turn, end_t, code2)
            (1, 120, 10, 50, 3),    # early p2w=1 win -> rem=70 -> 1.00
            (1, 120, 10, 50, 1),    # early p2w=1 loss -> rem=70 -> 0.00
            (1, 120, 95, 110, 3),   # tail p2w=1 win -> tl=25, rem=10 -> 0.5 + 0.5*(1 - 0.5*20/30)
            (1, 120, 110, 120, 1),  # tail p2w=1 adjudication loss -> tl=10, rem=0 -> 0.25
            (2, 240, 20, 180, 3),   # early p2w=2 win -> rem=60 -> 1.00
            (2, 240, 215, 225, 3),  # tail p2w=2 win -> tl=25, rem=15 -> 0.875
            (2, 160, 140, 155, 3),  # clamp_reset_turn_cap shrunk p2w=2 tail -> tl=20, cap=160, rem=5
            (3, 360, 40, 300, 3),   # early p2w=3 win -> rem=60 -> 1.00
            (3, 360, 340, 360, 3),  # tail p2w=3 adjudication win -> tl=20, rem=0 -> 0.75
        ]
        r_gen = np.zeros(len(gen_rows), dtype=L.MSTA_DTYPE_S50)
        gc_gen = np.zeros(len(gen_rows), dtype=GN.MLGC_DTYPE)
        for i, (p2w, actual_cap, turn, end_t, code2) in enumerate(gen_rows):
            r_gen[i]["turn"] = turn
            r_gen[i]["outcome"] = make_oc(code2, turn, end_t)
            r_gen[i]["rscal"][4] = min(max(actual_cap - turn, 0), 30) / 30.0
            gc_gen[i]["gen_scal"][7] = float(p2w) / 5.0
            gc_gen[i]["gen_scal"][9] = r_gen[i]["rscal"][4]
        gctx_gen = GN.GctxSidecar(gc_gen)
        caps_inf = L.infer_t1_turn_cap(r_gen, gctx=gctx_gen)
        self.assertEqual(caps_inf.tolist(), [row[1] for row in gen_rows])
        z_gen, _ = L.outcome_value_discounted(r_gen, turn_cap=caps_inf)
        for i, (_, actual_cap, _, end_t, code2) in enumerate(gen_rows):
            self.assertAlmostEqual(float(z_gen[i]), rust_terminal_value(end_t, actual_cap, code2), places=6)

        # 3. Stale `fixed_holdout` (`p2w=1, turn_cap=50`): `infer_t1_turn_cap` auto-detects cap=50 from tail records!
        fh_rows = [
            (0, 18, 3),   # early win: rem=32 >= 30 -> 1.00
            (10, 35, 3),  # early record, late win: rem=15 -> 0.875
            (25, 40, 1),  # tail record (tl=25): rem=10 -> 0.5 - 0.5*(1 - 0.5*20/30)
            (40, 50, 3),  # tail record (tl=10): adjudication -> 0.75
        ]
        r_fh = np.zeros(len(fh_rows), dtype=L.MSTA_DTYPE_S50)
        gc_fh = np.zeros(len(fh_rows), dtype=GN.MLGC_DTYPE)
        for i, (turn, end_t, code2) in enumerate(fh_rows):
            r_fh[i]["turn"] = turn
            r_fh[i]["outcome"] = make_oc(code2, turn, end_t)
            r_fh[i]["rscal"][4] = min(max(50 - turn, 0), 30) / 30.0
            gc_fh[i]["gen_scal"][7] = 1.0 / 5.0
        caps_fh = L.infer_t1_turn_cap(r_fh, gctx=GN.GctxSidecar(gc_fh))
        self.assertEqual(caps_fh.tolist(), [50, 50, 50, 50])
        z_fh, _ = L.outcome_value_discounted(r_fh, turn_cap=caps_fh)
        for i, (_, end_t, code2) in enumerate(fh_rows):
            self.assertAlmostEqual(float(z_fh[i]), rust_terminal_value(end_t, 50, code2), places=6)

        # 4. 100% backward compatibility with legacy REC_DTYPE (turn_cap=30), board10_spells virtual_turn, & zero-rscal
        r_leg = np.zeros(3, dtype=SL.REC_DTYPE)
        r_leg["turn"] = [0, 10, 20]
        r_leg["outcome"] = [make_oc(3, 0, 15), make_oc(1, 10, 25), make_oc(3, 20, 30)]
        r_leg["scalars"][:, 12] = [30.0 / 30.0, 20.0 / 30.0, 10.0 / 30.0]
        z_leg, _ = L.outcome_value_discounted(r_leg)
        for i, (end_t, code2) in enumerate(((15, 3), (25, 1), (30, 3))):
            self.assertAlmostEqual(float(z_leg[i]), rust_terminal_value(end_t, 30, code2), places=6)

        # Zero-rscal synthetic MSTA defaults cleanly to turn_cap=30
        r_syn = np.zeros(2, dtype=L.MSTA_DTYPE_S50)
        r_syn["turn"] = [0, 5]
        r_syn["outcome"] = [make_oc(3, 0, 15), make_oc(1, 5, 30)]
        z_syn, _ = L.outcome_value_discounted(r_syn)
        self.assertAlmostEqual(float(z_syn[0]), rust_terminal_value(15, 30, 3), places=6)
        self.assertAlmostEqual(float(z_syn[1]), rust_terminal_value(30, 30, 1), places=6)

        # Explicit "turn_cap" field on custom dtype (0 falls back to 30)
        custom_dt = np.dtype([("turn", "<u2"), ("outcome", "<u2"), ("turn_cap", "<u2")])
        r_cust = np.zeros(2, dtype=custom_dt)
        r_cust["turn"] = [10, 10]
        r_cust["outcome"] = [make_oc(3, 10, 50), make_oc(3, 10, 15)]
        r_cust["turn_cap"] = [120, 0]
        z_cust, _ = L.outcome_value_discounted(r_cust)
        self.assertAlmostEqual(float(z_cust[0]), 1.0, places=6)
        self.assertAlmostEqual(float(z_cust[1]), 0.875, places=6)

    def test_16_gen_e_var_l2_and_gen_e_sd_holdout(self):
        """P1: Verify `--gen-e-var-l2` (default 0.005) penalizes large `e_g2` variance cleanly
        (including low-visit candidates like BuyExtraCredit) without NaN/Inf, is strictly
        shift-invariant per group, actively shrinks `gen_e_sd`, and logs `gen_e_sd` in holdout."""
        import subprocess

        # 1. CLI arg default & override + negative/NaN validation
        a_def = L.parse_learner_args(["--arb-roster", "--spells-enabled", "--generaling", "--out", "/tmp/unused_gevl2"])
        self.assertAlmostEqual(a_def.gen_e_var_l2, 5e-3)
        a_ovr = L.parse_learner_args([
            "--arb-roster", "--spells-enabled", "--generaling", "--gen-e-var-l2", "0.02", "--out", "/tmp/unused_gevl2_2"
        ])
        self.assertAlmostEqual(a_ovr.gen_e_var_l2, 0.02)
        a_zero = L.parse_learner_args([
            "--arb-roster", "--spells-enabled", "--generaling", "--gen-e-var-l2", "0.0", "--out", "/tmp/unused_gevl2_0"
        ])
        self.assertAlmostEqual(a_zero.gen_e_var_l2, 0.0)

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        for bad in ("-0.01", "nan", "inf"):
            cp = subprocess.run(
                [sys.executable, os.path.join(repo_root, "python/minions_lattice_learner.py"),
                 "--out", "/tmp/unused_bad_gevl2", "--gen-e-var-l2", bad],
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(cp.returncode, 0, f"expected CLI error for --gen-e-var-l2 {bad}")

        # 2. Variance penalty: large spread vs small spread, shift invariance, low-visit BuyExtraCredit coverage, no NaN/Inf
        grp = torch.tensor([0, 0, 0, 0, 1, 1, 1], dtype=torch.int64)
        q_t = torch.tensor([0.70, 0.55, 0.45, 0.30, 0.65, 0.50, 0.40], dtype=torch.float32)
        # Note group 1 has ONLY 1 candidate with visits >= 4 (low-visit candidates visits=1,2 still get var_l2!)
        vis = torch.tensor([20.0, 12.0, 8.0, 1.0, 24.0, 2.0, 1.0], dtype=torch.float32)

        e_small = torch.tensor([0.6, 0.2, -0.2, -0.6, 0.4, -0.1, -0.3], dtype=torch.float32, requires_grad=True)
        e_large = torch.tensor([50.0, 10.0, -10.0, -50.0, 40.0, -10.0, -30.0], dtype=torch.float32, requires_grad=True)

        l_s, r_s, v_s = GN.gen_energy_loss(e_small, grp, q_t, vis, var_l2=5e-3, wf_min_visits=4, return_parts=True)
        l_l, r_l, v_l = GN.gen_energy_loss(e_large, grp, q_t, vis, var_l2=5e-3, wf_min_visits=4, return_parts=True)
        self.assertTrue(torch.isfinite(l_s) and torch.isfinite(l_l))
        self.assertGreater(float(v_l.detach()), 100.0 * float(v_s.detach()))
        self.assertGreater(float(l_l.detach()), float(l_s.detach()))

        # Shift invariance on both rank and var parts
        shifts = torch.tensor([123.4, -77.8], dtype=torch.float32)[grp]
        l_sh, r_sh, v_sh = GN.gen_energy_loss(e_large + shifts, grp, q_t, vis, var_l2=5e-3, wf_min_visits=4, return_parts=True)
        self.assertLess(abs(float((l_l - l_sh).detach())), 1e-4)
        self.assertLess(abs(float((r_l - r_sh).detach())), 1e-5)
        self.assertLess(abs(float((v_l - v_sh).detach())), 1e-3)

        # Backprop finite & non-zero grad on low-visit candidates (idx 3, 5, 6)!
        l_l.backward()
        self.assertTrue(torch.isfinite(e_large.grad).all())
        for low_vis_idx in (3, 5, 6):
            self.assertGreater(abs(float(e_large.grad[low_vis_idx])), 0.0, f"low-visit idx {low_vis_idx} must get var_l2 grad")

        # 3. `gen_energy_sd` exact formula & shrinkage under optimizer steps with var_l2=5e-3
        sd_expected = 0.5 * (float(e_large[:4].detach().std()) + float(e_large[4:].detach().std()))
        sd_got = GN.gen_energy_sd(e_large, grp, q_t)
        self.assertAlmostEqual(sd_got, sd_expected, places=5)

        e_opt = torch.tensor([6.0, 2.0, -2.0, -6.0, 5.0, 0.0, -5.0], dtype=torch.float32, requires_grad=True)
        sd_before = GN.gen_energy_sd(e_opt, grp, q_t)
        opt = torch.optim.SGD([e_opt], lr=1.0)
        for _ in range(25):
            opt.zero_grad()
            loss = GN.gen_energy_loss(e_opt, grp, q_t, vis, var_l2=5e-3, wf_min_visits=4)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(torch.isfinite(e_opt.grad).all())
            opt.step()
        sd_after = GN.gen_energy_sd(e_opt, grp, q_t)
        self.assertLess(sd_after, sd_before, f"expected gen_e_sd to shrink under var_l2=5e-3: {sd_before} -> {sd_after}")

    def test_17_proposal_fkl_over_budget_zero_spikes(self):
        """(a) `proposal_fkl_loss` masks & clamps over-budget `m_b_adj > floor(m_eff_rem)` rows cleanly
        with zero `-1e4` CE spikes (synthetic mixed, all-over-budget, AND real `g112/board_ebm` rows)."""
        torch.manual_seed(1701)
        prop = GN.BoardProposalNet().eval()
        n = 16
        zb = torch.randn(n, GN.D_EMB)
        tc = torch.randn(n, GN.D_EMB)
        m_rem = torch.full((n, 1), 1.0)
        lc, lm, li, lr_ = prop(zb, tc, m_rem, mask_over_budget=True)
        reg_c = torch.zeros(n, dtype=torch.int64)
        inc_b = torch.zeros(n, dtype=torch.int64)
        reb_b = torch.zeros(n, dtype=torch.int64)
        vis_b = torch.full((n,), 10.0)

        # Rows 0..1 are over-budget (m_adj = 2, 5 > m_rem = 1.0 -> -1e4 masked bin!), rows 2..15 are legal (0 or 1)
        m_adj = torch.tensor([2, 5] + [0, 1] * 7, dtype=torch.int64)
        # Verify bin 2 & 5 truly are -1e4 masked in lm!
        self.assertLess(float(lm[0, 0, 2]), -5000.0)
        self.assertLess(float(lm[1, 0, 5]), -5000.0)

        l_clean = GN.proposal_fkl_loss(
            lc[2:], lm[2:], li[2:], lr_[2:], reg_c[2:], m_adj[2:], inc_b[2:], reb_b[2:],
            weights=vis_b[2:], m_eff_rem=m_rem[2:],
        )
        l_with_mrem = GN.proposal_fkl_loss(
            lc, lm, li, lr_, reg_c, m_adj, inc_b, reb_b, weights=vis_b, m_eff_rem=m_rem,
        )
        l_no_mrem = GN.proposal_fkl_loss(
            lc, lm, li, lr_, reg_c, m_adj, inc_b, reb_b, weights=vis_b,
        )
        self.assertTrue(torch.isfinite(l_with_mrem) and float(l_with_mrem) < 20.0)
        self.assertTrue(torch.isfinite(l_no_mrem) and float(l_no_mrem) < 20.0)
        self.assertAlmostEqual(float(l_with_mrem), float(l_clean), places=5)
        self.assertAlmostEqual(float(l_no_mrem), float(l_clean), places=5)

        # All-over-budget batch -> exact 0.0 with finite zero gradient!
        lc_g = lc[:2].detach().clone().requires_grad_(True)
        lm_g = lm[:2].detach().clone().requires_grad_(True)
        l_all_over = GN.proposal_fkl_loss(
            lc_g, lm_g, li[:2], lr_[:2], reg_c[:2], m_adj[:2], inc_b[:2], reb_b[:2],
            weights=vis_b[:2], m_eff_rem=m_rem[:2],
        )
        self.assertEqual(float(l_all_over.detach()), 0.0)
        l_all_over.backward()
        self.assertTrue(torch.isfinite(lc_g.grad).all() and float(lc_g.grad.abs().max()) == 0.0)
        self.assertTrue(torch.isfinite(lm_g.grad).all() and float(lm_g.grad.abs().max()) == 0.0)

        # Real g112/board_ebm over-budget rows (read-only when present on disk)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        g112_d = os.path.join(repo_root, "data/models/minions/board10_gen_v1/data/g112")
        g113_gen = os.path.join(repo_root, "data/models/minions/board10_gen_v1/nets/g113/gen.pt")
        if os.path.isdir(os.path.join(g112_d, "board_ebm")) and os.path.isfile(g113_gen):
            r_bd, _ = GN.read_gen_chunks([g112_d], "board_ebm", GN.MLBD_MAGIC, GN.MLBD_DTYPE)
            pos = r_bd["is_pos"] > 0
            over = pos & (r_bd["m_b_adj"].astype(np.int64) > r_bd["m_eff_rem"].astype(np.int64))
            if bool(over.any()):
                bundle = GN.GeneralingBundle(ch_t2=48, trunk_ch=128).eval()
                bundle.load_state_dict(torch.load(g113_gen, map_location="cpu", weights_only=False))
                over_idx = np.flatnonzero(over)
                norm_idx = np.flatnonzero(pos & (~over))[:256]
                sub_b = r_bd[np.concatenate([over_idx, norm_idx])]
                with torch.no_grad():
                    zb_e = bundle.board_sum(
                        torch.from_numpy(np.ascontiguousarray(sub_b["pool_h128"])),
                        torch.from_numpy(np.ascontiguousarray(sub_b["hand_b"])),
                    )
                    tc_b = torch.from_numpy(np.ascontiguousarray(sub_b["tech_ctx"]))
                    mr_b = torch.from_numpy(sub_b["m_eff_rem"].astype(np.float32)).unsqueeze(-1)
                    lc_r, lm_r, li_r, lr_r = bundle.board_prop(zb_e, tc_b, mr_b)
                    fkl_r = GN.proposal_fkl_loss(
                        lc_r, lm_r, li_r, lr_r,
                        torch.from_numpy(sub_b["regime_c"].astype(np.int64)),
                        torch.from_numpy(sub_b["m_b_adj"].astype(np.int64)),
                        torch.from_numpy(sub_b["inc_me"].astype(np.int64)),
                        torch.from_numpy(sub_b["reb_opp"].astype(np.int64)),
                        weights=torch.from_numpy(sub_b["visits"].astype(np.float32)),
                        m_eff_rem=mr_b,
                    )
                self.assertTrue(torch.isfinite(fkl_r))
                self.assertLess(float(fkl_r), 5.0, f"expected zero spike on g112 over-budget rows, got {float(fkl_r)}")

    def test_18_mlbd_weight_zero_skips_mlbd_preserves_onnx_swa_and_opt(self):
        """(b) `--mlbd-weight 0.0` skips `MLBD` forward/backward steps completely (`board_ebm`/`board_prop`
        weights bit-exact unchanged, `grad_norm_modules.board_ebm == 0.0`), still exports valid
        `board_ebm.onnx`, and preserves SWA + `opt.pt` warm-load compatibility across `0.0 -> 1.0`."""
        import argparse

        rng = np.random.default_rng(1801)
        t0, net1, trunk, t2, _ = _build_tiny_spell_models(seed=1801)
        bundle = GN.GeneralingBundle(ch_t2=int(t2.ch), trunk_ch=int(net1.ch), spell_enc_init=t2.spell_enc)
        ebm_w0 = {k: v.detach().clone() for k, v in bundle.board_ebm.state_dict().items()}
        prop_w0 = {k: v.detach().clone() for k, v in bundle.board_prop.state_dict().items()}
        tech_w0 = bundle.techline_enc.in_proj.weight.detach().clone()

        with tempfile.TemporaryDirectory(prefix="mlbd_w0_") as td:
            d_mlg = os.path.join(td, "data")
            r1 = np.zeros(16, dtype=GN.MLG1_DTYPE)
            r1["game_id"] = np.arange(1, 17, dtype=np.uint64)
            r1["turn"] = 0
            r1["num_boards"] = 1
            r1["visits"] = 32
            r1["search_q"] = rng.uniform(0.3, 0.7, size=16).astype(np.float32)
            r1["outcome"] = rng.choice([0.0, 1.0], size=16).astype(np.float32)
            r1["t1_world_v"] = r1["search_q"]
            r1["tech_slots"] = rng.uniform(0.0, 1.0, size=(16, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float32)
            r1["gen_scal"] = rng.uniform(0.0, 1.0, size=(16, GN.GEN_SCAL_DIM)).astype(np.float32)
            r1["gen_scal"][:, 17] = 1.0
            r1["gen_scal"][:, 9] = 1.0
            r1["board_mask"][:, 0] = 1.0
            r1["pool_h128"] = rng.uniform(0.0, 1.0, size=(16, GN.B_MAX, 256)).astype(np.float32)
            r1["hand_b"] = rng.integers(0, 3, size=(16, GN.B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(d_mlg, "gen_t1", "chunk_0000.bin"), GN.MLG1_MAGIC, r1)
            r2 = np.zeros(24, dtype=GN.MLG2_DTYPE)
            r2["game_id"] = np.repeat(np.arange(1, 9, dtype=np.uint64), 3)
            r2["root_id"] = np.repeat(np.arange(8, dtype=np.uint32), 3)
            r2["visits"] = 12
            r2["multi_ply_q"] = rng.uniform(0.2, 0.8, size=24).astype(np.float32)
            r2["cand_delta"] = rng.uniform(-0.5, 0.5, size=(24, GN.CAND_DELTA_DIM)).astype(np.float32)
            GN.write_gen_chunk(os.path.join(d_mlg, "gen_t2", "chunk_0000.bin"), GN.MLG2_MAGIC, r2)
            rb = np.zeros(16, dtype=GN.MLBD_DTYPE)
            rb["game_id"] = np.repeat(np.arange(1, 9, dtype=np.uint64), 2)
            rb["regime_c"] = np.tile([0, 1], 8).astype(np.uint8)
            rb["is_pos"] = np.tile([1, 0], 8).astype(np.uint8)
            rb["visits"] = 20
            rb["m_b_adj"] = np.array([5, 0] + [1, 0] * 7, dtype=np.uint16)  # row 0 over-budget (5 > 1)
            rb["m_eff_rem"] = 1
            rb["pool_h128"] = rng.uniform(0.0, 1.0, size=(16, 256)).astype(np.float32)
            rb["hand_b"] = rng.integers(0, 3, size=(16, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            rb["tech_ctx"] = rng.uniform(-1.0, 1.0, size=(16, GN.D_EMB)).astype(np.float32)
            rb["next_pool_h128"] = rng.uniform(0.0, 1.0, size=(16, 256)).astype(np.float32)
            rb["next_hand_b"] = rng.integers(0, 3, size=(16, L.SPELL_CHANNELS, L.NUM_SPELLS), dtype=np.uint8)
            GN.write_gen_chunk(os.path.join(d_mlg, "board_ebm", "chunk_0000.bin"), GN.MLBD_MAGIC, rb)

            def _mk_args(out_p, mlbd_w, opt_init_p=""):
                return argparse.Namespace(
                    t1_arch="pos:128x2", arch="48x2", t1=None, init=None, out=out_p,
                    epochs=1.0, batch=8, t1_batch=8, t1_weight=1.0, prior_weight=1.0, value_weight=1.0,
                    energy_weight=0.2, energy_batch=2, energy_chunk_kids=128, energy_min_group_visits=0,
                    energy_only=False, energy_detach=True, energy_max_gens=0, energy_target="pairwise_ver",
                    energy_tau=0.05, energy_var_l2=5e-3, energy_wf_min_visits=4, t1_min_visits=1,
                    t1_int_min_visits=0, t1_visit_n0=0.0, node_visit_n0=0.0, min_cell_support=1,
                    t2_per_record_norm=True, t2_sub="t2", t2h_min_turns=0, t2h_drop_kids=False,
                    t2h_share=0.0, min_prior_share=0.0, all_visit_targets=False, freeze_bn=True,
                    bn_momentum=None, bn_recal=0, energy_bn_recal=0, freeze_trunk=False, t2_detach=False,
                    t1_node=True, outcome_weight=0.2, outcome_weight_min=None, outcome_weight_max=None,
                    outcome_discount=True, anchor=0.0, lr=5e-5, wd=1e-4, opt_init=opt_init_p,
                    opt_warm_schedule="constant", adam_no_decay_1d=True, swa_start=0.5, ema_decay=0.0,
                    grad_clip=0.0, holdout_every=5, hash_holdout=True, holdout_energy_max=2,
                    skip_holdout_before=True, fixed_holdout_dir=None, average=None, value_prior_tau=0.0,
                    trunk_lr_scale=0.3, seed=18, mlbd_weight=mlbd_w,
                )

            o1 = os.path.join(td, "o_mlbd0")
            o2 = os.path.join(td, "o_mlbd1")
            sc = torch.amp.GradScaler("cpu", enabled=False)
            m1 = GN.run_split_global_rl_train(
                t0, trunk, t2, bundle, [d_mlg], o1, torch.device("cpu"),
                _mk_args(o1, 0.0), L._fp32, sc, train_generaling=True, _sl=SL,
            )
            self.assertEqual(m1["gen_batch_plan"]["mlbd"], 0)
            self.assertEqual(m1["gen_batch_plan"]["mlbd_sub"], 0)
            self.assertEqual(m1["grad_norm_modules"]["board_ebm"]["mean"], 0.0)
            self.assertEqual(m1["grad_norm_modules"]["board_ebm"]["max"], 0.0)
            self.assertGreater(m1["grad_norm_modules"]["gen_core"]["mean"], 0.0)
            # board_ebm & board_prop weights stayed bit-exact unchanged while techline_enc updated!
            for k, v0 in ebm_w0.items():
                self.assertEqual(float((bundle.board_ebm.state_dict()[k] - v0).abs().max()), 0.0)
            for k, v0 in prop_w0.items():
                self.assertEqual(float((bundle.board_prop.state_dict()[k] - v0).abs().max()), 0.0)
            self.assertGreater(float((bundle.techline_enc.in_proj.weight.detach() - tech_w0).abs().max()), 0.0)
            # board_ebm.onnx still exported cleanly & valid in ORT!
            ebm_onnx = os.path.join(o1, "board_ebm.onnx")
            self.assertTrue(os.path.isfile(ebm_onnx))
            _assert_onnx_hygiene(ebm_onnx)
            sess_e = _ort_session(ebm_onnx)
            self.assertEqual(len(sess_e.get_outputs()), 7)
            # Telemetry emitted accurately (1 over-budget pos row, 0 regime1 pos rows since odd rows are neg!)
            self.assertEqual(m1["gen_telemetry"]["over_budget_mlbd_pos"], 1)
            self.assertEqual(m1["gen_telemetry"]["mlbd_regime1_pos"], 0)
            for tk in ("p0_win", "p0_sq", "p0_v_g1_bias", "over_budget_mlbd_pos", "mlbd_regime1_pos"):
                self.assertIn(tk, m1["gen_telemetry"])
                self.assertIn(tk, m1["holdout"])

            # Toggling mlbd_weight=0.0 -> 1.0 warm-loads opt.pt cleanly!
            m2 = GN.run_split_global_rl_train(
                t0, trunk, t2, bundle, [d_mlg], o2, torch.device("cpu"),
                _mk_args(o2, 1.0, os.path.join(o1, "opt.pt")), L._fp32, sc, train_generaling=True, _sl=SL,
            )
            self.assertTrue(m2["opt_warm_loaded"])
            self.assertEqual(m2["opt_schedule"], "warm_constant")
            self.assertGreater(m2["grad_norm_modules"]["board_ebm"]["mean"], 0.0)

    def test_19_gencore_loss_rebalance_discounted_outcomes_and_techline_grad_scale(self):
        """(c) Verify CLI defaults, `mlg1_outcome_value_discounted`, `live_techline_ctx` `grad_scale`,
        and that new `GenCore` loss weights drop `l_g2_e / l_g1` grad norm ratio from ~15-36x to ~1-4x."""
        # 1. CLI defaults
        a = L.parse_learner_args(["--arb-roster", "--spells-enabled", "--generaling", "--out", "/tmp/unused_gc_def"])
        self.assertAlmostEqual(a.gen_v_scale, 2.5)
        self.assertAlmostEqual(a.gen_e_weight, 0.15)
        self.assertAlmostEqual(a.gen_e_dq_margin, 0.01)
        self.assertAlmostEqual(a.gen_tw_weight, 0.0)
        self.assertAlmostEqual(a.gen_outcome_weight, 0.5)
        self.assertAlmostEqual(a.techline_board_grad_scale, 0.0)
        self.assertAlmostEqual(a.mlbd_weight, 1.0)

        # 2. mlg1_outcome_value_discounted parity with Rust StepState::terminal_value
        r = np.zeros(5, dtype=GN.MLG1_DTYPE)
        r["game_id"] = [10, 10, 20, 30, 40]
        r["turn"] = [0, 119, 96, 50, 10]
        r["outcome"] = [1.0, 0.0, 1.0, 1.0, -1.0]
        r["gen_scal"][:, 9] = [1.0, 1.0 / 30.0, 24.0 / 30.0, 1.0, 1.0]
        zd = GN.mlg1_outcome_value_discounted(r)
        # Game 10 hit cap (min_tl=1 -> rem=0 -> win=0.75, loss=0.25)
        self.assertAlmostEqual(float(zd[0]), 0.75, places=6)
        self.assertAlmostEqual(float(zd[1]), 0.25, places=6)
        # Game 20 ended at rem=24 (eff_end=6 -> margin=0.5*(1 - 0.5*6/30)=0.45 -> win=0.95)
        self.assertAlmostEqual(float(zd[2]), 0.95, places=6)
        # Game 30 ended >=30 turns before cap (rem=30 -> win=1.0)
        self.assertAlmostEqual(float(zd[3]), 1.0, places=6)
        # Game 40 unknown outcome -> -1.0
        self.assertAlmostEqual(float(zd[4]), -1.0, places=6)

        # 3. live_techline_ctx grad_scale=0.0 (stop-grad) vs 0.1 (exact 0.1x grad, identical forward)
        torch.manual_seed(1903)
        tenc = GN.TechlineEncoder().train()
        arr_gc = np.zeros(4, dtype=GN.MLGC_DTYPE)
        arr_gc["tech_slots"] = np.random.default_rng(1903).uniform(0, 1, size=(4, GN.MAX_TECHLINE, GN.TECH_SLOT_DIM)).astype(np.float16)
        arr_gc["gen_scal"] = np.random.default_rng(1904).uniform(0, 1, size=(4, GN.GEN_SCAL_DIM)).astype(np.float16)
        gctx = GN.GctxSidecar(arr_gc)
        idx = torch.arange(4)

        tenc.zero_grad(set_to_none=True)
        out0 = gctx.live_techline_ctx(tenc, idx, torch.device("cpu"), grad_scale=0.0)
        self.assertFalse(out0.requires_grad)

        tenc.zero_grad(set_to_none=True)
        out1 = gctx.live_techline_ctx(tenc, idx, torch.device("cpu"), grad_scale=1.0)
        self.assertEqual(float((out1.detach() - out0).abs().max()), 0.0)
        out1.pow(2).sum().backward()
        g1_full = tenc.in_proj.weight.grad.detach().clone()

        tenc.zero_grad(set_to_none=True)
        out_p1 = gctx.live_techline_ctx(tenc, idx, torch.device("cpu"), grad_scale=0.1)
        self.assertEqual(float((out_p1.detach() - out0).abs().max()), 0.0)
        out_p1.pow(2).sum().backward()
        g1_p1 = tenc.in_proj.weight.grad.detach().clone()
        self.assertLess(float((g1_p1 - 0.1 * g1_full).abs().max()), 1e-5)

        # 4. Real g113 + data/g113 grad-norm ratio verification (old 15-36x -> new 1-4x!)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        g113_gen = os.path.join(repo_root, "data/models/minions/board10_gen_v1/nets/g113/gen.pt")
        g113_d = os.path.join(repo_root, "data/models/minions/board10_gen_v1/data/g113")
        if os.path.isfile(g113_gen) and os.path.isdir(os.path.join(g113_d, "gen_t1")):
            bundle = GN.GeneralingBundle(ch_t2=48, trunk_ch=128).train()
            bundle.load_state_dict(torch.load(g113_gen, map_location="cpu", weights_only=False))
            r_g1, _, r_g2, _, g2_all = GN.read_gen_t1_t2_paired([g113_d])
            r_g1_ocd = GN.mlg1_outcome_value_discounted(r_g1)
            rng_g = np.random.default_rng(1913)
            sel1 = rng_g.choice(np.flatnonzero(r_g1["visits"] >= 16), size=256, replace=False)
            sel2 = rng_g.choice(len(g2_all), size=128, replace=False)

            def _gn(m):
                return math.sqrt(sum(float(p.grad.detach().float().pow(2).sum()) for p in m.parameters() if p.grad is not None))

            def _measure_ratios(v_s, e_w, dq_m, tw_w, oc_w, disc):
                bundle.zero_grad(set_to_none=True)
                sub = r_g1[sel1]
                tc = bundle.techline_enc(torch.from_numpy(np.ascontiguousarray(sub["tech_slots"])), torch.from_numpy(np.ascontiguousarray(sub["gen_scal"])))
                zb = bundle.board_sum(
                    torch.from_numpy(np.ascontiguousarray(sub["pool_h128"])).reshape(-1, 256),
                    torch.from_numpy(np.ascontiguousarray(sub["hand_b"])).reshape(-1, L.SPELL_CHANNELS, L.NUM_SPELLS),
                ).reshape(-1, GN.B_MAX, GN.D_EMB)
                zu = bundle.board_agg(zb, torch.from_numpy(np.ascontiguousarray(sub["board_mask"])))
                _, vg1 = bundle.gen_t1(tc, zu, torch.from_numpy(np.ascontiguousarray(sub["gen_scal"])))
                sq = torch.from_numpy(np.ascontiguousarray(sub["search_q"]))
                oc = torch.from_numpy(np.ascontiguousarray(r_g1_ocd[sel1] if disc else sub["outcome"]))
                tw = torch.from_numpy(np.ascontiguousarray(sub["t1_world_v"]))
                lg1 = (vg1 - sq).pow(2).mean()
                if tw_w > 0 and bool((tw >= 0).any()):
                    lg1 = lg1 + tw_w * (vg1[tw >= 0] - tw[tw >= 0]).pow(2).mean()
                if oc_w > 0 and bool((oc >= 0).any()):
                    lg1 = lg1 + oc_w * (vg1[oc >= 0] - oc[oc >= 0]).pow(2).mean()
                (v_s * lg1).backward()
                g1_bs = _gn(bundle.board_sum)

                bundle.zero_grad(set_to_none=True)
                rids = [g2_all[int(i)][0] for i in sel2]
                sub_r = r_g1[rids]
                tc_r = bundle.techline_enc(torch.from_numpy(np.ascontiguousarray(sub_r["tech_slots"])), torch.from_numpy(np.ascontiguousarray(sub_r["gen_scal"])))
                zb_r = bundle.board_sum(
                    torch.from_numpy(np.ascontiguousarray(sub_r["pool_h128"])).reshape(-1, 256),
                    torch.from_numpy(np.ascontiguousarray(sub_r["hand_b"])).reshape(-1, L.SPELL_CHANNELS, L.NUM_SPELLS),
                ).reshape(-1, GN.B_MAX, GN.D_EMB)
                zu_r = bundle.board_agg(zb_r, torch.from_numpy(np.ascontiguousarray(sub_r["board_mask"])))
                gh_r, _ = bundle.gen_t1(tc_r, zu_r, torch.from_numpy(np.ascontiguousarray(sub_r["gen_scal"])))
                cd_l, grp_l, q_l, v_l = [], [], [], []
                for lg_i, gi in enumerate(sel2):
                    sc = r_g2[g2_all[int(gi)][1]]
                    cd_l.append(sc["cand_delta"])
                    grp_l.append(np.full(len(sc), lg_i, dtype=np.int64))
                    q_l.append(sc["multi_ply_q"])
                    v_l.append(sc["visits"])
                eg, _ = bundle.gen_t2(gh_r, torch.from_numpy(np.concatenate(grp_l)), torch.from_numpy(np.ascontiguousarray(np.concatenate(cd_l))))
                (e_w * GN.gen_energy_loss(
                    eg, torch.from_numpy(np.concatenate(grp_l)),
                    torch.from_numpy(np.ascontiguousarray(np.concatenate(q_l))),
                    torch.from_numpy(np.ascontiguousarray(np.concatenate(v_l))),
                    var_l2=5e-3, wf_min_visits=4, dq_margin=dq_m,
                )).backward()
                g2e_bs = _gn(bundle.board_sum)
                return g2e_bs / max(g1_bs, 1e-8)

            r_old = _measure_ratios(1.0, 1.0, 0.0, 0.5, 0.25, False)
            r_new = _measure_ratios(2.5, 0.15, 0.01, 0.0, 0.5, True)
            self.assertGreater(r_old, 10.0, f"expected old ratio > 10x, got {r_old:.2f}x")
            self.assertLess(r_new, 4.0, f"expected new ratio < 4x, got {r_new:.2f}x")
            self.assertGreater(r_new, 0.5, f"expected new ratio > 0.5x, got {r_new:.2f}x")

    def test_20_value_mse_rec_resists_high_kid_outlier(self):
        """(d) Verify per-record `value_mse_rec` prevents a single high-kid Spawn outlier (like g107's
        474-kid record) from dominating holdout MSE."""
        # 10 normal records (2 kids each, err=0.05 -> mse=0.0025) + 1 outlier record (474 kids, err=0.9 -> mse=0.81)
        nb = 11
        counts = [2] * 10 + [474]
        rec_of = torch.repeat_interleave(torch.arange(nb), torch.tensor(counts))
        se = torch.cat([torch.full((20,), 0.05 ** 2), torch.full((474,), 0.9 ** 2)])
        km = torch.ones_like(se)
        val_mse_kid = float(se.mean())
        rec_kcnt = torch.zeros(nb).index_add_(0, rec_of, km)
        rec_ksum = torch.zeros(nb).index_add_(0, rec_of, se)
        val_mse_rec = float((rec_ksum / rec_kcnt).mean())
        # Per-kid MSE is blown up to ~0.778, whereas per-record MSE stays ~0.076 (>10x smaller!)
        self.assertGreater(val_mse_kid, 0.75)
        self.assertLess(val_mse_rec, 0.08)

    def test_21_opt_init_regroup_g113_trunk_lr_scale_and_warm_constant(self):
        """(e) Verify loading real `g113/opt.pt` (2 groups, lr=1.5e-4) with `--trunk-lr-scale 0.3`,
        `--lr 5e-5`, and `--opt-warm-schedule constant` cleanly remaps param groups `2->4` on CPU
        and executes an AdamW step with zero crash (plus synthetic 2->4->2 round-trip)."""
        # 1. Synthetic 2 -> 4 -> 2 regrouping round-trip (always runs even without g113 on disk)
        t0, net1, trunk, t2, _ = _build_tiny_spell_models(seed=2101)
        bundle = GN.GeneralingBundle(ch_t2=int(t2.ch), trunk_ch=int(net1.ch), spell_enc_init=t2.spell_enc)
        bn_crc = L._bn_stats_crc(net1, t2, t0, bundle)
        all_named = (
            [(f"t0.{n}", p) for n, p in t0.named_parameters()]
            + [(f"t2.{n}", p) for n, p in t2.named_parameters()]
            + [(f"net1.{n}", p) for n, p in net1.named_parameters()]
            + [(f"gen.{n}", p) for n, p in bundle.named_parameters()]
        )
        g2, gn2, gs2, _ = L._build_opt_groups([("main", all_named, 1.5e-4)], 1e-4, True)
        opt2 = torch.optim.AdamW(g2, lr=1.5e-4, weight_decay=1e-4)
        for p in [p for _, p in all_named]:
            p.grad = torch.full_like(p, 0.01)
        opt2.step()
        c2 = L._opt_compat_dict(gn2, gs2, 1.5e-4, 1e-4, True, True, (1.0, 1.0, 1.0), False, False, bn_crc)

        with tempfile.TemporaryDirectory(prefix="opt_regroup_") as td:
            p2 = os.path.join(td, "opt2.pt")
            torch.save({"compat": c2, "state_dict": opt2.state_dict()}, p2)

            split_sets = [
                ("main", [(f"t2.{n}", p) for n, p in t2.named_parameters()] + [(f"gen.{n}", p) for n, p in bundle.named_parameters()], 5e-5),
                ("trunk", [(f"t0.{n}", p) for n, p in t0.named_parameters()] + [(f"net1.{n}", p) for n, p in net1.named_parameters()], 5e-5 * 0.3),
            ]
            g4, gn4, gs4, _ = L._build_opt_groups(split_sets, 1e-4, True)
            opt4 = torch.optim.AdamW(g4, lr=5e-5, weight_decay=1e-4)
            c4 = L._opt_compat_dict(gn4, gs4, 5e-5, 1e-4, True, True, (1.0, 1.0, 1.0), False, False, bn_crc)
            ok, msg = L._try_load_opt_init(opt4, p2, c4, torch.device("cpu"))
            self.assertTrue(ok, msg)
            self.assertIn("remapped param groups 2->4", msg)
            sched4, sname4, mlr4 = L._build_scheduler(opt4, g4, 20, ok, True, "constant")
            self.assertEqual(sname4, "warm_constant")
            self.assertAlmostEqual(mlr4, 2.5e-5, places=10)
            self.assertAlmostEqual(opt4.param_groups[0]["lr"], 2.5e-5, places=10)
            self.assertAlmostEqual(opt4.param_groups[2]["lr"], 7.5e-6, places=10)
            # Every param preserved step == 1.0 & non-zero exp_avg_sq, and opt4.step() runs cleanly!
            self.assertEqual(len(opt4.state), len(all_named))
            for p in [p for _, p in all_named]:
                self.assertEqual(float(opt4.state[p]["step"]), 1.0)
                p.grad = torch.full_like(p, 0.01)
            opt4.step()
            sched4.step()

        # 2. Real g113/opt.pt CPU test (read-only when present on disk)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        g113_dir = os.path.join(repo_root, "data/models/minions/board10_gen_v1/nets/g113")
        if os.path.isfile(os.path.join(g113_dir, "opt.pt")):
            saved_sl = (SL.NORM, SL.GPOOL, SL.GPOOL_SE)
            try:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = "bn", True, True
                t0_r = L.RosterT0Net(d_unit=L.D_UNIT_SPELLS_FULL)
                t0_r.load_state_dict(torch.load(os.path.join(g113_dir, "t0.pt"), map_location="cpu", weights_only=False))
                n1_r = L.build_t1_arb(
                    "pos:128x10", hex_planes=False, rich_head=False, pos_tf=0,
                    d_unit=L.D_UNIT_SPELLS_FULL, n_global_scalars=L.N_GLOBAL_SCALARS_S50,
                    per_side_necro=True, dur_feat_dim=L.DUR_FEAT_DIM_FULL, t1_split_world=True,
                )
                n1_r.load_state_dict(torch.load(os.path.join(g113_dir, "net.pt"), map_location="cpu", weights_only=False))
                t2_r = L.T2NetArb(
                    128, 48, 6, lview=True, heads=0, energy_arch="conv3x3_pool",
                    vhead_res=False, kid_move_gather=True, kid_adv=False,
                    d_unit=L.D_UNIT_SPELLS_FULL, n_global_scalars=L.N_GLOBAL_SCALARS_S50,
                    per_side_necro=True, lv_slots=L.LV_SLOTS_SPELLS_K104,
                    dur_feat_dim=L.DUR_FEAT_DIM_FULL, flags_dim=L.FLAGS_DIM_FULL,
                )
                t2_r.load_state_dict(torch.load(os.path.join(g113_dir, "t2.pt"), map_location="cpu", weights_only=False))
                gb_r = GN.GeneralingBundle(ch_t2=48, trunk_ch=128, spell_enc_init=t2_r.spell_enc)
                gb_r.load_state_dict(torch.load(os.path.join(g113_dir, "gen.pt"), map_location="cpu", weights_only=False))
            finally:
                SL.NORM, SL.GPOOL, SL.GPOOL_SE = saved_sl

            bn_crc_r = L._bn_stats_crc(n1_r, t2_r, t0_r, gb_r)
            sets_r = [
                ("main", [(f"t2.{n}", p) for n, p in t2_r.named_parameters()] + [(f"gen.{n}", p) for n, p in gb_r.named_parameters()], 5e-5),
                ("trunk", [(f"t0.{n}", p) for n, p in t0_r.named_parameters()] + [(f"net1.{n}", p) for n, p in n1_r.named_parameters()], 5e-5 * 0.3),
            ]
            grps_r, gn_r, gs_r, _ = L._build_opt_groups(sets_r, 1e-4, True)
            opt_r = torch.optim.AdamW(grps_r, lr=5e-5, weight_decay=1e-4)
            comp_r = L._opt_compat_dict(gn_r, gs_r, 5e-5, 1e-4, True, True, (1.0, 1.0, 1.0), False, False, bn_crc_r)
            ok_r, msg_r = L._try_load_opt_init(opt_r, os.path.join(g113_dir, "opt.pt"), comp_r, torch.device("cpu"))
            self.assertTrue(ok_r, msg_r)
            self.assertIn("remapped param groups 2->4", msg_r)
            sched_r, sname_r, mlr_r = L._build_scheduler(opt_r, grps_r, 30, ok_r, True, "constant")
            self.assertEqual(sname_r, "warm_constant")
            self.assertAlmostEqual(mlr_r, 2.5e-5, places=10)
            self.assertAlmostEqual(opt_r.param_groups[0]["lr"], 2.5e-5, places=10)
            self.assertAlmostEqual(opt_r.param_groups[2]["lr"], 7.5e-6, places=10)
            # Execute one clean CPU AdamW step on a sample param from main and trunk
            p_m = next(t2_r.parameters())
            p_t = next(n1_r.parameters())
            p_m.grad = torch.zeros_like(p_m)
            p_t.grad = torch.zeros_like(p_t)
            opt_r.step()
            sched_r.step()
            self.assertTrue(torch.isfinite(p_m).all() and torch.isfinite(p_t).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
