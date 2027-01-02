"""Generaling (Techline) & Multi-Board Minions neural modules and static-shape ONNX export wrappers.

Strictly LayerNorm / RMSNorm only for all new modules (ZERO BatchNorm!).
All ONNX exports target opset 17, float-cast as Op #1 on every `uint8` input (TRT-10 UINT8 rule),
and `uint8_init == 0` verified via `minions_lattice_learner._check_onnx_no_uint8_init`.

Components:
  - `ScaledSpellEncoder`: `SpellEncoder` with `2.0 / clamp_min(offer_total, 2.0)` scaling on channel 3
    (`offer_mask`), bit-exact `1.0` at `offer_total <= 2` and bounded norm at `offer_total = 3..24`.
  - `PostCacheFiLM` (`film_proj`): zero-init `Linear(136 -> 96)` mapping
    `[global_scal(8), other_boards_b(64), techline_ctx(64)] -> film_gb[B, 96]`, applied strictly on
    `yh_base` as `yh_mod = yh_base[hidx] * (1 + tanh(gamma[b])) + beta[b]`, with helper to fold
    `w_scal_global @ global_scal[b]` into `tier1_world_head`'s per-row `beta[b, 48]`.
  - Engine 1 (`GenCoreExport` -> `gen_core.onnx`):
      `TechlineEncoder` (decoupled from `z_union`), `BoardSummarizer` (+ `vicreg_loss`),
      `BoardAgg` (`B_MAX = 5` static padded, bit-exact `0.0` at `B = 1` leave-one-out),
      `GenT1Head`, `GenT2Net` (+ shift-invariant `gen_energy_loss` with `--energy-var-l2 5e-3`).
  - Engine 2 (`BoardEbmExport` -> `board_ebm.onnx`):
      `CurriedBoardEbm` (structurally monotone `F_theta = sigmoid(logit_f)` via `softplus` positive
      weights on `(-m_b_adj, inc_me, -reb_opp)`, direct `LayerNorm(64)` `z'_b`, plus `pareto_cdf_loss`
      and `z_next_loss`) and `BoardProposalNet` (factorized discrete categorical logits + `proposal_fkl_loss`).
  - Split-Global Export Wrappers (`tier1_board.onnx`, `tier1_world_head.onnx`, `tier2.onnx`,
    `tier2_energy.onnx`) embedding `PostCacheFiLM` in-graph with per-row `(global_scal: f32[B, 8],
    ctx_128: f16[B, 128] = [other_boards_b (0..64), techline_ctx (64..128)])` + Python
    `SplitGlobalT2Adapter` matching TRT `SplitGlobalT2CompactStem` to `< 1e-6` on zero and nonzero
    mixed-money / mixed-context shared-trunk inputs.
"""

import copy
import glob
import json
import math
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L
from minions_steps_learner import CELLS, N, RMSNorm

# =============================================================================
# Frozen Generaling & Multi-Board Dimensions and Canonical Split-Global Schema
# =============================================================================
B_MAX = 5
D_EMB = 64
MAX_TECHLINE = L.MAX_ROSTER_SLOTS  # 24 slots (19 units + 3 specials = 22 used, padded to 24)
TECH_SLOT_DIM = 28  # [unit_stats(20), is_special(3), tier_idx/24, me_1st, me_2nd, opp_1st, opp_2nd]
GEN_SCAL_DIM = 28
GEN_T1_DIM = 192
CAND_DELTA_DIM = 36

# Global rscal indices canonicalized at PosNetArb's stem (`--t1-split-global`):
#   0: my_money/10        -> canonical $4  (0.4)
#   1: opp_money/10       -> canonical $4  (0.4)
#   4: turns_left/30      -> canonical 25  (25/30)
#  13: pts_left_me/3      -> canonical 1   (1/3)
#  14: pts_left_opp/3     -> canonical 1   (1/3)
#  15: pts_diff/3         -> canonical 0   (0.0)
#  16: me_gt1             -> canonical 0   (0.0)
#  17: opp_gt1            -> canonical 0   (0.0)
# Skipping T2-only rscal[9..12] maps these to sc_pos indices [0, 1, 4, 10, 11, 12, 13, 14].
GLOBAL_RSCAL_IDX = (0, 1, 4, 13, 14, 15, 16, 17)
GLOBAL_SC_POS_IDX = (0, 1, 4, 10, 11, 12, 13, 14)
GLOBAL_SCAL_DIM = len(GLOBAL_RSCAL_IDX)  # 8
CANONICAL_MU_GLOB = (
    0.4,
    0.4,
    25.0 / 30.0,
    1.0 / 3.0,
    1.0 / 3.0,
    0.0,
    0.0,
    0.0,
)
assert len(CANONICAL_MU_GLOB) == GLOBAL_SCAL_DIM

GEN_CTX_DIM = 2 * D_EMB  # 128 = [other_boards_b (0..64), techline_ctx (64..128)]
FILM_IN_DIM = GLOBAL_SCAL_DIM + GEN_CTX_DIM  # 8 + 64 + 64 = 136
FILM_CH = 48
FILM_OUT_DIM = 2 * FILM_CH  # 96

# Engine 2 discrete proposal cardinalities (strictly non-negative m_b_adj from max-doom baseline)
NUM_REGIMES = 3  # 0=(0,0), 1=(1,0), 2=(0,1)
NUM_M_BINS = 32  # m_b_adj in 0..31
NUM_INC_BINS = 14  # inc_b in 0..13
NUM_REB_BINS = 16  # reb_b in 0..15


def assert_no_batchnorm(module, name=None):
    """Assert that `module` contains zero BatchNorm layers (LayerNorm / RMSNorm only rule)."""
    found = [
        k
        for k, m in module.named_modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
    ]
    if found:
        label = name or module.__class__.__name__
        raise AssertionError(f"{label} contains forbidden BatchNorm layers: {found}")


def _make_rscal_canon_buffers(n_scalars=L.N_GLOBAL_SCALARS_S50, device=None):
    """Return `(local_mask[1, n_scalars], mu_glob_full[1, n_scalars])` for elementwise canonicalization."""
    ns = int(n_scalars)
    local_mask = torch.ones(1, ns, dtype=torch.float32, device=device)
    mu_full = torch.zeros(1, ns, dtype=torch.float32, device=device)
    for idx, mu in zip(GLOBAL_RSCAL_IDX, CANONICAL_MU_GLOB):
        local_mask[0, idx] = 0.0
        mu_full[0, idx] = float(mu)
    return local_mask, mu_full


def canonicalize_rscal_global(rscal, strip_money_from_nw=True):
    """Canonicalize global `rscal` indices `[0, 1, 4, 13, 14, 15, 16, 17]` to constant `CANONICAL_MU_GLOB`.

    By default (`strip_money_from_nw=True`), first strips `(money[0] - money[1]) / 20 = 0.5 * (rscal[:, 0] - rscal[:, 1])`
    from `rscal[:, 5]` (`nw_diff`) to yield pure `board_nw_diff` before canonicalizing `GLOBAL_RSCAL_IDX`.
    Idempotent on already-canonicalized tensors (since `mu_glob[0] == mu_glob[1] == 0.4` => `0.5 * (r0 - r1) == 0.0`).

    Wave-2 Rust `PubBoardCache` key note (`arb_pub_board_fp`): because `/10.0` and `/20.0` are non-dyadic
    in IEEE-754 `f32`, `r5 - 0.5 * (r0 - r1)` can differ by 1 ULP across equal-board money pairs
    (e.g. `B = 3`, `money = [0, 0]` -> `0x3e19999a` vs `[17, 4]` -> `0x3e199999`). Rust `arb_pub_board_fp`
    MUST hash the exact integer `(20.0 * r5 - 10.0 * (r0 - r1)).round() as i32` (i.e. exact integer
    `board_nw[0] - board_nw[1]`) rather than raw `f32::to_bits()` so 1-ULP float drift never causes false
    `PubBoardCache` misses."""
    out = rscal.clone()
    if strip_money_from_nw:
        out[:, 5] = out[:, 5] - 0.5 * (out[:, 0] - out[:, 1])
    for idx, mu in zip(GLOBAL_RSCAL_IDX, CANONICAL_MU_GLOB):
        out[:, idx] = float(mu)
    return out


def extract_global_scal(rscal):
    """Extract the 8 global scalars `[rscal[:, i] for i in GLOBAL_RSCAL_IDX]` -> `[B, 8]`."""
    idx = torch.tensor(GLOBAL_RSCAL_IDX, dtype=torch.long, device=rscal.device)
    return rscal.index_select(1, idx)


def extract_w_scal_global(t2, folded=None, include_nw_money_split=True):
    """Extract `w_scal_global: [ch, 8]` from `T2NetArb`'s folded `w_scal_root`.

    When `include_nw_money_split=True`, folds `+0.5 * w_scal_root[:, 5]` into column 0 (`my_money/10`)
    and `-0.5 * w_scal_root[:, 5]` into column 1 (`opp_money/10`) so that:
      `w_scal_local @ rscal_board_local + w_scal_global @ global_scal == w_scal_root @ rscal_full`
    holds algebraically with `0.0` error when `rscal_board_local[:, 5] = board_nw_diff`."""
    f = L.fold_t2_arb_weights(t2) if folded is None else folded
    root_mask = t2.root_scal_mask.detach().float().to(f["w_scal"].device)
    w_scal_root = f["w_scal"] * root_mask  # [ch, n_scalars]
    idx = torch.tensor(GLOBAL_RSCAL_IDX, dtype=torch.long, device=w_scal_root.device)
    w_glob = w_scal_root.index_select(1, idx).clone()  # [ch, 8]
    if include_nw_money_split:
        w_nw = w_scal_root[:, 5]
        w_glob[:, 0] = w_glob[:, 0] + 0.5 * w_nw
        w_glob[:, 1] = w_glob[:, 1] - 0.5 * w_nw
    return w_glob


def perturb_global_scalars_cf(
    rscal,
    nscal=None,
    grp=None,
    generator=None,
    p_cf=1.0,
    money_sigma=6.0,
    money_max=25.0,
    p_uniform_money=0.30,
    p_turn_perturb=0.50,
    p_score_perturb=0.50,
    max_turns=30,
):
    """Physically consistent counterfactual perturbation of global `(money, turns_left, scores)` scalars.

    Perturbs `rscal` at `GLOBAL_RSCAL_IDX = [0, 1, 4, 13, 14, 15, 16, 17]` AND `rscal[:, 5]` (`nw_diff`)
    by exact integer dollar/turn/point deltas matching `crates/games/minions/src/lview.rs`
    (`precompute_arb_base`, `write_arb_mp_scalars`, `arb_decided_and_scalars_with_board`,
    `arb_post_only_scalars`, `arb_pcb_scalars`, `arb_decl_inputs`):
      - `rscal_cf[:, 0] = rscal[:, 0] + dm0` (`>= 0`, exact $1 steps `/ 10.0`)
      - `rscal_cf[:, 1] = rscal[:, 1] + dm1` (`>= 0`, exact $1 steps `/ 10.0`)
      - `rscal_cf[:, 5] = rscal[:, 5] + 0.5 * ((r0_cf - r0) - (r1_cf - r1))`
      - `rscal_cf[:, 4] = turns_left_cf / 30.0` (integer in `1..max_turns`)
      - `rscal_cf[:, 13] = pts_me_cf / 3.0`, `rscal_cf[:, 14] = pts_opp_cf / 3.0`,
        `rscal_cf[:, 15] = (pts_opp_cf - pts_me_cf) / 3.0`,
        `rscal_cf[:, 16] = float(pts_me_cf > 1)`, `rscal_cf[:, 17] = float(pts_opp_cf > 1)`

    When `nscal` is provided:
      - `grp is None` (T2, 1:1 with `rscal`): clamps `dm0_int >= -min(m0, n0_int)` and
        `dm1_int >= -min(m1, n1_int)` so BOTH `rscal_cf` and `nscal_cf` stay `>= 0` (100% affordable,
        no `saturating_sub` clipping), shifting `nscal[:, 0]`, `nscal[:, 1]`, `nscal[:, 5]` by the
        exact same `(dm0, dm1)` and copying `rscal_cf[:, 4]` and `rscal_cf[:, 13:18]` into `nscal_cf`.
      - `grp is not None` (T1E, `M` children mapped to `B` roots via `grp`): clamps
        `dm0_int[g] >= -min(m0[g], second_max_n0[g])` (guaranteeing `>= 2` affordable children per
        group!) and `dm1_int[g] >= -min(m1[g], min_c n1_c[g])`, returning `child_keep[M]` indicating
        every child physically affordable under `(r0_cf, r1_cf)` (`n0_cf >= 0` and `n1_cf >= 0`).

    Guarantees `canonicalize_rscal_global(rscal_cf, strip_money_from_nw=True)` matches
    `canonicalize_rscal_global(rscal, strip_money_from_nw=True)` (bit-exact on all non-`r5` indices,
    and within <= 2 ULP on `r5` with exact integer `round(20*r5)` invariance).
    """
    dev = rscal.device
    dt = rscal.dtype
    B = int(rscal.shape[0])
    rscal_f = rscal.float()
    rscal_cf = rscal_f.clone()
    nscal_cf = nscal.float().clone() if nscal is not None else None

    if B == 0 or float(p_cf) <= 0.0:
        cf_mask = torch.zeros(B, dtype=torch.bool, device=dev)
        if nscal is None:
            return rscal_cf.to(dtype=dt), cf_mask
        if grp is None:
            return rscal_cf.to(dtype=dt), nscal_cf.to(dtype=nscal.dtype), cf_mask
        child_keep = torch.ones(int(nscal.shape[0]), dtype=torch.bool, device=dev)
        return rscal_cf.to(dtype=dt), nscal_cf.to(dtype=nscal.dtype), cf_mask, child_keep

    if float(p_cf) >= 1.0:
        cf_mask = torch.ones(B, dtype=torch.bool, device=dev)
    else:
        cf_mask = torch.rand(B, generator=generator, device=dev) < float(p_cf)

    m0 = torch.round(rscal_f[:, 0] * 10.0)
    m1 = torch.round(rscal_f[:, 1] * 10.0)
    m_max = float(money_max)

    # Sample counterfactual money targets (70% local integer jitter N(0, money_sigma), 30% uniform 0..20)
    u_mode0 = torch.rand(B, generator=generator, device=dev)
    u_mode1 = torch.rand(B, generator=generator, device=dev)
    jit0 = torch.round(torch.randn(B, generator=generator, device=dev) * float(money_sigma))
    jit1 = torch.round(torch.randn(B, generator=generator, device=dev) * float(money_sigma))
    uni_hi = max(1, min(int(round(m_max)), 20) + 1)
    uni0 = torch.randint(0, uni_hi, (B,), generator=generator, device=dev).float()
    uni1 = torch.randint(0, uni_hi, (B,), generator=generator, device=dev).float()
    cand_m0 = torch.where(u_mode0 < float(p_uniform_money), uni0, m0 + jit0).clamp(0.0, m_max)
    cand_m1 = torch.where(u_mode1 < float(p_uniform_money), uni1, m1 + jit1).clamp(0.0, m_max)
    dm0_int = cand_m0 - m0
    dm1_int = cand_m1 - m1

    child_keep = None
    if nscal is not None:
        nscal_f = nscal.float()
        n0_int = torch.round(nscal_f[:, 0] * 10.0)
        n1_int = torch.round(nscal_f[:, 1] * 10.0)
        if grp is None:
            min_m0 = torch.minimum(m0, n0_int)
            min_m1 = torch.minimum(m1, n1_int)
            dm0_int = torch.maximum(dm0_int, -min_m0)
            dm1_int = torch.maximum(dm1_int, -min_m1)
        else:
            grp_l = grp.long()
            # Lower bound on dm1_int[g]: keep ALL children n1_cf >= 0
            min_n1_g = torch.full((B,), 1e6, device=dev, dtype=torch.float32)
            min_n1_g.scatter_reduce_(0, grp_l, n1_int, reduce="amin", include_self=True)
            min_n1_g = torch.where(min_n1_g > 1e5, m1, min_n1_g)
            dm1_int = torch.maximum(dm1_int, -torch.minimum(m1, min_n1_g))
            # Lower bound on dm0_int[g]: keep >= 2 physically affordable children per group
            sec_max_n0 = torch.zeros(B, device=dev, dtype=torch.float32)
            for g in range(B):
                n0_g = n0_int[grp_l == g]
                if int(n0_g.numel()) >= 2:
                    top2 = torch.topk(n0_g, k=2, largest=True).values
                    sec_max_n0[g] = top2[1]
                elif int(n0_g.numel()) == 1:
                    sec_max_n0[g] = n0_g[0]
            dm0_int = torch.maximum(dm0_int, -torch.minimum(m0, sec_max_n0))

    dm0_int = torch.where(cf_mask, dm0_int, torch.zeros_like(dm0_int))
    dm1_int = torch.where(cf_mask, dm1_int, torch.zeros_like(dm1_int))

    # Apply exact money + nw_diff deltas to rscal_cf
    r0_new = (m0 + dm0_int).clamp(min=0.0) / 10.0
    r1_new = (m1 + dm1_int).clamp(min=0.0) / 10.0
    r0_cf = torch.where(cf_mask, r0_new, rscal_f[:, 0])
    r1_cf = torch.where(cf_mask, r1_new, rscal_f[:, 1])
    dr0 = r0_cf - rscal_f[:, 0]
    dr1 = r1_cf - rscal_f[:, 1]
    rscal_cf[:, 0] = r0_cf
    rscal_cf[:, 1] = r1_cf
    rscal_cf[:, 5] = rscal_f[:, 5] + 0.5 * (dr0 - dr1)

    # Turns-left perturbation (`rscal[:, 4] = turns_left / 30.0`, 50% endgame 1..29, 50% full 30)
    turn_m = cf_mask & (torch.rand(B, generator=generator, device=dev) < float(p_turn_perturb))
    if bool(turn_m.any()):
        mt = int(max_turns)
        tl_end = torch.randint(1, max(2, mt), (B,), generator=generator, device=dev).float()
        tl_full = torch.full((B,), float(mt), device=dev, dtype=torch.float32)
        tl_cf = torch.where(torch.rand(B, generator=generator, device=dev) < 0.5, tl_end, tl_full)
        rscal_cf[:, 4] = torch.where(turn_m, tl_cf / float(mt), rscal_cf[:, 4])

    # Multi-point score perturbation (`rscal[:, 13..18]`, matching `write_arb_mp_scalars` in lview.rs)
    score_m = cf_mask & (torch.rand(B, generator=generator, device=dev) < float(p_score_perturb))
    if bool(score_m.any()):
        p_me_uni = torch.randint(1, 4, (B,), generator=generator, device=dev).float()
        p_op_uni = torch.randint(1, 4, (B,), generator=generator, device=dev).float()
        is_mp11 = torch.rand(B, generator=generator, device=dev) < 0.40
        p_me_cf = torch.where(is_mp11, torch.ones_like(p_me_uni), p_me_uni)
        p_op_cf = torch.where(is_mp11, torch.ones_like(p_op_uni), p_op_uni)
        rscal_cf[:, 13] = torch.where(score_m, p_me_cf / 3.0, rscal_cf[:, 13])
        rscal_cf[:, 14] = torch.where(score_m, p_op_cf / 3.0, rscal_cf[:, 14])
        rscal_cf[:, 15] = torch.where(score_m, (p_op_cf - p_me_cf) / 3.0, rscal_cf[:, 15])
        rscal_cf[:, 16] = torch.where(score_m, (p_me_cf > 1.0).float(), rscal_cf[:, 16])
        rscal_cf[:, 17] = torch.where(score_m, (p_op_cf > 1.0).float(), rscal_cf[:, 17])

    if nscal is None:
        return rscal_cf.to(dtype=dt), cf_mask

    nscal_f = nscal.float()
    idx_r = grp.long() if grp is not None else torch.arange(B, device=dev, dtype=torch.long)
    cf_n = cf_mask[idx_r]
    dm0_n = dm0_int[idx_r]
    dm1_n = dm1_int[idx_r]
    n0_int = torch.round(nscal_f[:, 0] * 10.0)
    n1_int = torch.round(nscal_f[:, 1] * 10.0)
    n0_raw = n0_int + dm0_n
    n1_raw = n1_int + dm1_n
    if grp is not None:
        child_keep = (n0_raw >= 0.0) & (n1_raw >= 0.0)
    n0_cf = torch.where(cf_n, n0_raw.clamp(min=0.0) / 10.0, nscal_f[:, 0])
    n1_cf = torch.where(cf_n, n1_raw.clamp(min=0.0) / 10.0, nscal_f[:, 1])
    dn0 = n0_cf - nscal_f[:, 0]
    dn1 = n1_cf - nscal_f[:, 1]
    nscal_cf[:, 0] = n0_cf
    nscal_cf[:, 1] = n1_cf
    nscal_cf[:, 5] = nscal_f[:, 5] + 0.5 * (dn0 - dn1)
    nscal_cf[:, 4] = torch.where(cf_n, rscal_cf[idx_r, 4], nscal_f[:, 4])
    nscal_cf[:, 13:18] = torch.where(cf_n.unsqueeze(1), rscal_cf[idx_r, 13:18], nscal_f[:, 13:18])

    if grp is None:
        return rscal_cf.to(dtype=dt), nscal_cf.to(dtype=nscal.dtype), cf_mask
    return rscal_cf.to(dtype=dt), nscal_cf.to(dtype=nscal.dtype), cf_mask, child_keep


# =============================================================================
# 1. Offer-Scaled SpellEncoder (`2.0 / clamp_min(offer_total, 2.0)`)
# =============================================================================
class ScaledSpellEncoder(nn.Module):
    """Drop-in `SpellEncoder` with `2.0 / clamp_min(offer_total, 2.0)` scaling on the `offer_mask` channel
    (channel 3 for 4-ch mover-observable, channel 4 for 5-ch dual-hand world encoder).

    - Bit-exact `1.0` multiplier whenever `offer_total <= 2` (exact IEEE-754 parity with `L.SpellEncoder`).
    - Prevents `bmm` norm blowup when `offer_total = B + 1 + k` reaches `5..24`.
    - Op #1 on `spell_u8: uint8[B, C, 46]` is `spell_u8.float()` before any Slice/Transpose/Mul/Reshape.
    """

    def __init__(self, emb_dim=L.SPELL_EMB_DIM, h_dim=L.SPELL_H_DIM, ctx_dim=L.SPELL_CTX_DIM, spell_channels=L.SPELL_CHANNELS):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.h_dim = int(h_dim)
        self.ctx_dim = int(ctx_dim)
        self.spell_channels = int(spell_channels)
        if self.spell_channels not in L.VALID_WORLD_RSPELL_CHANNELS:
            raise ValueError(
                f"unsupported ScaledSpellEncoder spell_channels={self.spell_channels}; expected one of {L.VALID_WORLD_RSPELL_CHANNELS}"
            )
        scales = L.SPELL_CNT_SCALE_5 if self.spell_channels == L.SPELL_WORLD_CHANNELS else L.SPELL_CNT_SCALE_4
        self.register_buffer("spell_meta", torch.from_numpy(L.SPELL_META_TABLE.copy()), persistent=False)
        self.register_buffer(
            "cnt_scale",
            torch.tensor(scales, dtype=torch.float32).view(1, self.spell_channels, 1),
            persistent=False,
        )
        self.spell_emb = nn.Parameter(torch.randn(L.NUM_SPELLS, self.emb_dim) * 0.05)
        self.in_proj = nn.Linear(8 + self.emb_dim + self.spell_channels, self.h_dim)
        self.ctx_proj = nn.Linear(self.spell_channels * self.h_dim, self.ctx_dim)

    @classmethod
    def from_legacy(cls, legacy_enc):
        """Construct a `ScaledSpellEncoder` with exact copied weights from `L.SpellEncoder` (4-ch or 5-ch)."""
        sc = int(getattr(legacy_enc, "spell_channels", L.SPELL_CHANNELS))
        mod = cls(emb_dim=legacy_enc.emb_dim, h_dim=legacy_enc.h_dim, ctx_dim=legacy_enc.ctx_dim, spell_channels=sc)
        mod.load_state_dict(legacy_enc.state_dict(), strict=True)
        return mod.to(device=legacy_enc.spell_emb.device)

    def forward_float(self, sp_f, dtype=None):
        """Run on an already-cast float tensor `sp_f: float[B, C, 46]` (`C in {4, 5}`)."""
        dt = sp_f.dtype if dtype is None else dtype
        if sp_f.dtype != dt:
            sp_f = sp_f.to(dtype=dt)
        # Last channel (`offer_mask`, idx 3 for 4-ch or idx 4 for 5-ch) scaling: 2.0 / clamp_min(offer_total, 2.0)
        offer_idx = self.spell_channels - 1
        offer_total = sp_f[:, offer_idx : offer_idx + 1, :].sum(dim=2, keepdim=True)  # [B, 1, 1]
        offer_scale = 2.0 / torch.clamp_min(offer_total, 2.0)  # [B, 1, 1]
        one_ch = offer_scale * 0.0 + 1.0  # static broadcast, zero dynamic Shape/Expand
        ch_scale = torch.cat([one_ch] * offer_idx + [offer_scale], dim=1)  # [B, C, 1]

        sp_norm = sp_f * (self.cnt_scale.to(dtype=dt) * ch_scale)  # [B, C, 46]
        sp_cnts = sp_norm.transpose(1, 2)  # [B, 46, C]
        base_s = torch.cat([self.spell_meta.to(dtype=dt), self.spell_emb.to(dtype=dt)], dim=1)  # [46, 32]
        base_b = base_s.unsqueeze(0) + (sp_cnts[:, :, :1] * 0.0)
        spell_h = F.silu(self.in_proj(torch.cat([base_b, sp_cnts], dim=2)))  # [B, 46, 32]
        pooled = torch.bmm(sp_norm, spell_h).reshape(-1, self.spell_channels * self.h_dim)  # [B, C*32]
        spell_ctx = F.silu(self.ctx_proj(pooled))  # [B, 32]
        return spell_ctx, spell_h

    def forward(self, spell_u8, dtype=None):
        # OP #1: Cast UINT8 -> FLOAT32 before ANY Slice/Mul/Transpose/Reshape (TRT-10 UINT8 rule)
        sp_f = spell_u8.float()
        return self.forward_float(sp_f, dtype=dtype)


def forward_scaled_spell_enc(spell_enc, spell_u8, dtype=None):
    """Run offer-scaled (`2.0 / clamp_min(offer_total, 2.0)`) forward directly on an existing
    `L.SpellEncoder` or `ScaledSpellEncoder` (4-ch or 5-ch) WITHOUT copying parameters (preserves live gradients!)."""
    sc = int(getattr(spell_enc, "spell_channels", L.SPELL_CHANNELS))
    if spell_u8.shape[1] != sc:
        spell_u8 = (
            L.promote_rspell_4_to_5_tensor(spell_u8)
            if sc == L.SPELL_WORLD_CHANNELS
            else L.demote_rspell_5_to_4_tensor(spell_u8)
        )
    sp_f = spell_u8.float()
    dt = sp_f.dtype if dtype is None else dtype
    if sp_f.dtype != dt:
        sp_f = sp_f.to(dtype=dt)
    offer_idx = sc - 1
    offer_total = sp_f[:, offer_idx : offer_idx + 1, :].sum(dim=2, keepdim=True)
    offer_scale = 2.0 / torch.clamp_min(offer_total, 2.0)
    one_ch = offer_scale * 0.0 + 1.0
    ch_scale = torch.cat([one_ch] * offer_idx + [offer_scale], dim=1)
    sp_norm = sp_f * (spell_enc.cnt_scale.to(dtype=dt) * ch_scale)
    sp_cnts = sp_norm.transpose(1, 2)
    base_s = torch.cat([spell_enc.spell_meta.to(dtype=dt), spell_enc.spell_emb.to(dtype=dt)], dim=1)
    base_b = base_s.unsqueeze(0) + (sp_cnts[:, :, :1] * 0.0)
    spell_h = F.silu(spell_enc.in_proj(torch.cat([base_b, sp_cnts], dim=2)))
    pooled = torch.bmm(sp_norm, spell_h).reshape(-1, sc * spell_enc.h_dim)
    spell_ctx = F.silu(spell_enc.ctx_proj(pooled))
    return spell_ctx, spell_h


# =============================================================================
# 2. Post-Cache FiLM Producer (`PostCacheFiLM`)
# =============================================================================
class PostCacheFiLM(nn.Module):
    """Nonlinear 2-layer zero-init post-cache FiLM producer (`Linear(136 -> 128) -> SiLU -> Linear(128 -> 96)`).

    First layer (`fc1`) is Kaiming-initialized (O(1) step-1 gradients, no double-zero saddle);
    output layer (`film_proj`) is zero-initialized -> exact `0.0` at step 0, while expressing nonlinear
    money/points thresholds (e.g. afford vs cannot-afford a $6 unit) once trained!

    Inputs:
      - `global_scal`: `[..., 8]` (turn-start root `rscal` at `GLOBAL_RSCAL_IDX`; T2 already receives
        per-node money via `nscal`, so `global_scal` is consistently turn-start root globals across
        `tier1_world_head`, `tier2`, and `tier2_energy`)
      - `other_boards_b`: `[..., 64]` (leave-one-out `BoardAgg`, bit-exact `0.0` at `B = 1`)
      - `techline_ctx`: `[..., 64]` (from `TechlineEncoder`)
    Output:
      - `film_gb`: `[..., 96]` (`[gamma(48), beta(48)]`), exact `0.0` at step 0.

    Applied strictly on `yh_base` as:
      `yh_mod = yh_base[hidx] * (1.0 + tanh(gamma[b])) + beta[b]`.
    """

    def __init__(self, dim_post=FILM_IN_DIM, ch=FILM_CH, hidden=128):
        super().__init__()
        self.dim_post = int(dim_post)
        self.ch = int(ch)
        self.hidden = int(hidden)
        self.fc1 = nn.Linear(self.dim_post, self.hidden)
        self.film_proj = nn.Linear(self.hidden, 2 * self.ch)
        # Zero untrained other_boards_b / techline_ctx input columns so Phase-0 training on
        # (gscal, 0, 0) never injects random Kaiming shock at Phase-1 step 0 (#136)!
        # fc1.weight[:, :GLOBAL_SCAL_DIM] & fc1.bias stay Kaiming-init; once film_proj trains,
        # fc1.weight[:, GLOBAL_SCAL_DIM:] receives O(1) step-1 gradients with zero saddle point.
        with torch.no_grad():
            self.fc1.weight[:, GLOBAL_SCAL_DIM:].zero_()
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

    def forward(self, global_scal, other_boards_b, techline_ctx):
        dt = self.film_proj.weight.dtype
        x = torch.cat(
            [global_scal.to(dtype=dt), other_boards_b.to(dtype=dt), techline_ctx.to(dtype=dt)],
            dim=-1,
        )
        return self.film_proj(F.silu(self.fc1(x)))

    def forward_ctx128(self, global_scal, ctx_128):
        """Compute `film_gb` from `global_scal: [..., 8]` and packed `ctx_128: [..., 128]`
        where `ctx_128 = [other_boards_b (0..64), techline_ctx (64..128)]` (exact column order
        matching `PostCacheFiLM.forward`)."""
        ctx_f = ctx_128.float()
        other_boards_b = ctx_f[..., :D_EMB]
        techline_ctx = ctx_f[..., D_EMB:]
        return self.forward(global_scal.float(), other_boards_b, techline_ctx)

    def forward_for_world_head(self, global_scal, other_boards_b, techline_ctx, w_scal_global):
        """Compute `film_gb` with `F.linear(global_scal, w_scal_global)` folded into `beta[..., ch:]`."""
        gb = self.forward(global_scal, other_boards_b, techline_ctx)
        gamma, beta = torch.split(gb, self.ch, dim=-1)
        beta_w = beta + F.linear(global_scal.to(dtype=beta.dtype), w_scal_global.to(dtype=beta.dtype))
        return torch.cat([gamma, beta_w], dim=-1)

    @staticmethod
    def apply_to_yh_base(yh_base_gathered, film_gb, ch=None):
        """Apply per-row `film_gb: [B, 2*ch]` strictly onto `yh_base_gathered: [B, ch, N, N]`."""
        c = int(ch) if ch is not None else int(yh_base_gathered.shape[1])
        fg = film_gb.to(dtype=yh_base_gathered.dtype)
        gamma, beta = torch.split(fg, c, dim=1)
        g_map = (1.0 + torch.tanh(gamma)).reshape(-1, c, 1, 1)
        b_map = beta.reshape(-1, c, 1, 1)
        return yh_base_gathered * g_map + b_map


# =============================================================================
# 3. Engine 1: `TechlineEncoder`, `BoardSummarizer`, `BoardAgg`, `GenT1Head`, `GenT2Net`
# =============================================================================
class SwiGLUBlock(nn.Module):
    """Pre-LayerNorm SwiGLU MLP residual block (LayerNorm-only, zero BatchNorm)."""

    def __init__(self, dim, ffn_dim=None):
        super().__init__()
        self.dim = int(dim)
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else self.dim
        self.norm = nn.LayerNorm(self.dim)
        self.up = nn.Linear(self.dim, 2 * self.ffn_dim, bias=False)
        self.down = nn.Linear(self.ffn_dim, self.dim, bias=False)

    def forward(self, x):
        gu = self.up(self.norm(x))
        g, u = torch.split(gu, self.ffn_dim, dim=-1)
        return x + self.down(F.silu(g) * u)


class TechlineBlock(nn.Module):
    """Pre-RMSNorm SwiGLU Transformer block over 24 static techline slots with learned `pos_bias`."""

    def __init__(self, dim=64, heads=4, ffn_dim=128):
        super().__init__()
        assert dim % heads == 0, (dim, heads)
        self.dim = int(dim)
        self.heads = int(heads)
        self.hd = self.dim // self.heads
        self.ffn_dim = int(ffn_dim)
        self.n1 = RMSNorm(self.dim)
        self.n2 = RMSNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.o = nn.Linear(self.dim, self.dim, bias=False)
        self.pos_bias = nn.Parameter(torch.zeros(self.heads, MAX_TECHLINE, MAX_TECHLINE))
        self.up = nn.Linear(self.dim, 2 * self.ffn_dim, bias=False)
        self.down = nn.Linear(self.ffn_dim, self.dim, bias=False)

    def forward(self, x):
        qkv = self.qkv(self.n1(x)).reshape(-1, MAX_TECHLINE, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = self.pos_bias.unsqueeze(0).to(dtype=q.dtype)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * (self.hd ** -0.5) + bias, dim=-1)
        y = torch.matmul(attn, v).transpose(1, 2).reshape(-1, MAX_TECHLINE, self.dim)
        x = x + self.o(y)
        gu = self.up(self.n2(x))
        g, u = torch.split(gu, self.ffn_dim, dim=-1)
        return x + self.down(F.silu(g) * u)


class TechlineEncoder(nn.Module):
    """Decoupled techline encoder (ZERO `z_union` dependency!).

    Inputs:
      - `tech_slots: f32[N, 24, 28]`
      - `gen_scal: f32[N, 28]`
    Output:
      - `techline_ctx: f32[N, 64]` (2-layer Pre-RMSNorm SwiGLU Transformer + LayerNorm readout).
    """

    def __init__(
        self,
        slot_dim=TECH_SLOT_DIM,
        scal_dim=GEN_SCAL_DIM,
        dim=64,
        heads=4,
        ffn_dim=128,
        layers=2,
        out_dim=D_EMB,
    ):
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.scal_dim = int(scal_dim)
        self.dim = int(dim)
        self.out_dim = int(out_dim)
        self.in_proj = nn.Linear(self.slot_dim, self.dim)
        self.scal_to_tok = nn.Linear(self.scal_dim, self.dim, bias=False)
        self.slot_pos = nn.Parameter(torch.zeros(1, MAX_TECHLINE, self.dim))
        self.blocks = nn.ModuleList([TechlineBlock(self.dim, heads, ffn_dim) for _ in range(int(layers))])
        self.slot_readout = nn.Linear(self.dim, 8)
        self.out_mlp = nn.Sequential(
            RMSNorm(MAX_TECHLINE * 8 + self.scal_dim),
            nn.Linear(MAX_TECHLINE * 8 + self.scal_dim, 128),
            nn.SiLU(),
            nn.Linear(128, self.out_dim),
            nn.LayerNorm(self.out_dim),
        )

    def forward(self, tech_slots, gen_scal):
        ts = tech_slots.float()
        gs = gen_scal.float()
        x = self.in_proj(ts) + self.scal_to_tok(gs).unsqueeze(1) + self.slot_pos.to(dtype=ts.dtype)
        for blk in self.blocks:
            x = blk(x)
        flat = self.slot_readout(x).reshape(-1, MAX_TECHLINE * 8)
        return self.out_mlp(torch.cat([flat, gs], dim=-1))


class BoardSummarizer(nn.Module):
    """Post-`PubBoardCache` board summarizer:
      `[pool_h128(256) = cat(GAP(128), GMP(128)), spell_ctx_b(32)] -> 288 -> 128 -> 64 + LN -> z_b[N, 64]`.
    """

    def __init__(self, pool_dim=256, out_dim=D_EMB, spell_enc=None):
        super().__init__()
        self.pool_dim = int(pool_dim)
        self.out_dim = int(out_dim)
        self.spell_enc = ScaledSpellEncoder.from_legacy(spell_enc) if isinstance(spell_enc, L.SpellEncoder) else (
            copy.deepcopy(spell_enc) if isinstance(spell_enc, ScaledSpellEncoder) else ScaledSpellEncoder()
        )
        in_dim = self.pool_dim + self.spell_enc.ctx_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, self.out_dim),
            nn.LayerNorm(self.out_dim),
        )

    def forward_float(self, pool_h128, hand_b_f):
        sp_ctx, _ = self.spell_enc.forward_float(hand_b_f, dtype=torch.float32)
        return self.mlp(torch.cat([pool_h128.float(), sp_ctx], dim=-1))

    def forward(self, pool_h128, hand_b_u8):
        # OP #1 on uint8: float cast inside ScaledSpellEncoder
        sp_ctx, _ = self.spell_enc(hand_b_u8, dtype=torch.float32)
        return self.mlp(torch.cat([pool_h128.float(), sp_ctx], dim=-1))


def vicreg_loss(z_b, var_weight=1.0, cov_weight=0.04, target_std=1.0, eps=1e-4, return_parts=False):
    """15-line VICReg variance + covariance regularizer on `z_b: [N, D]` (replaces 15.7 MB `Enc_EMA`)."""
    z = z_b.float()
    n, d = z.shape
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(float(target_std) - std).mean()
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(n - 1, 1)
    off_diag_sq = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    cov_loss = off_diag_sq / max(d, 1)
    tot = float(var_weight) * var_loss + float(cov_weight) * cov_loss
    if return_parts:
        return tot, var_loss, cov_loss
    return tot


class BoardAgg(nn.Module):
    """Static `B_MAX = 5` padded permutation-invariant board set aggregator (zero `attn_pool`).

    Inputs:
      - `z_boards: [N, 5, 64]`
      - `mask: [N, 5]` (`1.0` active, `0.0` padded)
    Computes:
      `[sum_b(m_b * z_b), max_b(masked z_b), count / 5.0]` (`129d`)
      -> `any_active * LayerNorm(MLP(129 -> 128 -> 64))`
    Guarantees bit-exact `+0.0` when `count == 0` (including `B = 1` leave-one-out) and exact
    permutation invariance across any ordering of active boards `B = 2..5`.
    """

    def __init__(self, d_emb=D_EMB, b_max=B_MAX):
        super().__init__()
        self.d_emb = int(d_emb)
        self.b_max = int(b_max)
        self.mlp = nn.Sequential(
            nn.Linear(2 * self.d_emb + 1, 128),
            nn.SiLU(),
            nn.Linear(128, self.d_emb),
            nn.LayerNorm(self.d_emb),
        )
        self.register_buffer("loo_eye", 1.0 - torch.eye(self.b_max, dtype=torch.float32), persistent=False)

    def forward(self, z_boards, mask):
        z = z_boards.float()  # [N, B_MAX, D]
        m = (mask.float() > 0.5).to(dtype=z.dtype)  # [N, B_MAX]
        m3 = m.unsqueeze(-1)  # [N, B_MAX, 1]
        count = m.sum(dim=1, keepdim=True)  # [N, 1]
        active = count > 0.5  # [N, 1]
        z_sum = (z * m3).sum(dim=1)  # [N, D]
        # Finite sentinel avoids -inf*0 = NaN while remaining strictly below LayerNorm activations
        neg_sent = z * 0.0 - 1.0e4
        z_masked = torch.where(m3 > 0.5, z, neg_sent)
        z_max = torch.where(active, z_masked.max(dim=1).values, torch.zeros_like(z_sum))
        feat = torch.cat([z_sum, z_max, count * (1.0 / float(self.b_max))], dim=-1)  # [N, 129]
        raw = self.mlp(feat)
        return torch.where(active, raw, torch.zeros_like(raw))

    def forward_with_loo(self, z_boards, mask):
        """Compute `(z_union: [N, 64], other_boards: [N, 5, 64])` with leave-one-out masks.

        For `B = 1`, `other_boards` is bit-exact `0.0` on all 5 slots.
        """
        z = z_boards.float()
        m = (mask.float() > 0.5).to(dtype=z.dtype)  # [N, B_MAX]
        z_union = self.forward(z, m)

        # Evaluate all B_MAX leave-one-out subsets in one batched pass without Python loops
        loo_masks = m.unsqueeze(1) * self.loo_eye.to(dtype=z.dtype).unsqueeze(0)  # [N, B_MAX, B_MAX]
        z_rep = z.unsqueeze(1).expand(-1, self.b_max, -1, -1).reshape(-1, self.b_max, self.d_emb)
        m_rep = loo_masks.reshape(-1, self.b_max)
        other = self.forward(z_rep, m_rep).reshape(-1, self.b_max, self.d_emb)
        # Keep inactive/padded board slots bit-exact 0.0 as well
        other = torch.where(m.unsqueeze(-1) > 0.5, other, torch.zeros_like(other))
        return z_union, other


class GenT1Head(nn.Module):
    """Generaling Tier-1 head fusing `[techline_ctx(64), z_union(64), gen_scal(28)] -> (g_h[N, 192], v_g1[N])`."""

    def __init__(self, d_emb=D_EMB, scal_dim=GEN_SCAL_DIM, out_dim=GEN_T1_DIM):
        super().__init__()
        self.d_emb = int(d_emb)
        self.scal_dim = int(scal_dim)
        self.out_dim = int(out_dim)
        in_dim = 2 * self.d_emb + self.scal_dim  # 156
        self.in_proj = nn.Linear(in_dim, self.out_dim)
        self.block = SwiGLUBlock(self.out_dim, ffn_dim=self.out_dim)
        self.out_norm = nn.LayerNorm(self.out_dim)
        self.v_head = nn.Sequential(
            nn.Linear(self.out_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward_logits(self, techline_ctx, z_union, gen_scal):
        x = torch.cat([techline_ctx.float(), z_union.float(), gen_scal.float()], dim=-1)
        g_h = self.out_norm(self.block(self.in_proj(x)))
        v_logit = self.v_head(g_h).squeeze(-1)
        return g_h, v_logit

    def forward(self, techline_ctx, z_union, gen_scal):
        g_h, v_logit = self.forward_logits(techline_ctx, z_union, gen_scal)
        return g_h, torch.sigmoid(v_logit)


class GenT2Net(nn.Module):
    """Generaling Tier-2 move scorer: `(g_h[G, 192], grp[M], cand_delta[M, 36]) -> (energy_g[M], v_g2[M])`.

    3-layer Pre-LayerNorm SwiGLU MLP (`width = 192`). Energy is raw unbounded scalar consumed via
    mean-centered `(E - mean(E)) / tau_gen` and trained with shift-invariant `gen_energy_loss`.
    """

    def __init__(self, g_dim=GEN_T1_DIM, delta_dim=CAND_DELTA_DIM, width=192, layers=3):
        super().__init__()
        self.g_dim = int(g_dim)
        self.delta_dim = int(delta_dim)
        self.width = int(width)
        self.in_proj = nn.Linear(self.g_dim + self.delta_dim, self.width)
        self.blocks = nn.ModuleList([SwiGLUBlock(self.width, ffn_dim=self.width) for _ in range(int(layers))])
        self.out_norm = nn.LayerNorm(self.width)
        self.energy_head = nn.Linear(self.width, 1)
        self.v_head = nn.Sequential(
            nn.Linear(self.width, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward_logits(self, g_h, grp, cand_delta):
        h_m = g_h.float().index_select(0, grp.long())
        x = self.in_proj(torch.cat([h_m, cand_delta.float()], dim=-1))
        for blk in self.blocks:
            x = blk(x)
        x = self.out_norm(x)
        energy_g = self.energy_head(x).squeeze(-1)
        v_logit = self.v_head(x).squeeze(-1)
        return energy_g, v_logit

    def forward(self, g_h, grp, cand_delta):
        energy_g, v_logit = self.forward_logits(g_h, grp, cand_delta)
        return energy_g, torch.sigmoid(v_logit)


def gen_energy_loss(
    energy_g,
    grp,
    target_q,
    visits,
    var_l2=5e-3,
    wf_min_visits=4,
    dq_margin=0.0,
    return_parts=False,
):
    """Shift-invariant pairwise ranking loss + within-group variance L2 (`--gen-e-var-l2`, default `5e-3`).

    Strictly shift-invariant: adding any per-group constant `c[g]` to `energy_g[grp == g]` leaves
    BOTH the pairwise ranking term and the within-group variance term identically unchanged.
    Pairwise ranking filters verified candidates by `visits >= wf_min_visits`, while `var_l2`
    penalizes centered variance `mean((e_g2 - mean_g(e_g2))^2)` across ALL valid candidates in each
    group (preventing low-visit options like `BuyExtraCredit` from drifting unbounded).
    """
    e = energy_g.float()
    q = target_q.float()
    vis = visits.float()
    g_ids = grp.long()
    zero = e.sum() * 0.0
    if e.numel() == 0:
        if return_parts:
            return zero, zero, zero
        return zero

    _, inv, counts = torch.unique(g_ids, return_inverse=True, return_counts=True)
    n_groups = int(counts.numel())
    k_max = int(counts.max().item())
    if n_groups == 0 or k_max < 2:
        if return_parts:
            return zero, zero, zero
        return zero

    order = torch.argsort(inv, stable=True)
    inv_s = inv[order]
    e_s = e[order]
    q_s = q[order]
    vis_s = vis[order]
    starts = torch.cumsum(counts, dim=0) - counts
    pos = torch.arange(e_s.numel(), device=e.device, dtype=torch.long) - starts[inv_s]

    valid_s = torch.isfinite(q_s) & torch.isfinite(e_s)
    ver_s = valid_s & (vis_s >= float(wf_min_visits))
    e_valid = e_s[valid_s]
    zero = e_valid.sum() * 0.0

    e_pad = torch.zeros((n_groups, k_max), device=e.device, dtype=torch.float32)
    q_pad = torch.zeros((n_groups, k_max), device=e.device, dtype=torch.float32)
    valid_2d = torch.zeros((n_groups, k_max), device=e.device, dtype=torch.bool)
    ver_2d = torch.zeros((n_groups, k_max), device=e.device, dtype=torch.bool)
    # Index only finite entries so non-finite elements never enter the autograd graph.
    inv_v = inv_s[valid_s]
    pos_v = pos[valid_s]
    e_pad[inv_v, pos_v] = e_valid
    q_pad[inv_v, pos_v] = q_s[valid_s]
    valid_2d[inv_v, pos_v] = True
    ver_2d[inv_s[ver_s], pos[ver_s]] = True

    if float(var_l2) > 0.0:
        vf = valid_2d.float()
        cnt_v = vf.sum(dim=1)
        has_var = cnt_v >= 2.0
        mean_e = (e_pad * vf).sum(dim=1) / cnt_v.clamp_min(1.0)
        var_g = ((e_pad - mean_e[:, None]) * vf).pow(2).sum(dim=1) / cnt_v.clamp_min(1.0)
        n_var = has_var.float().sum()
        var_loss = torch.where(
            n_var > 0.0,
            (var_g * has_var.float()).sum() / n_var.clamp_min(1.0),
            zero,
        )
    else:
        var_loss = zero

    ver_cnt = ver_2d.sum(dim=1)
    max_elems = 4_000_000
    chunk_g = max(1, max_elems // max(k_max * k_max, 1))
    rank_sum = zero
    n_rank = torch.zeros((), device=e.device, dtype=torch.float32)
    margin = float(dq_margin)
    for c0 in range(0, n_groups, chunk_g):
        c1 = min(c0 + chunk_g, n_groups)
        ec = e_pad[c0:c1]
        qc = q_pad[c0:c1]
        vc = ver_2d[c0:c1]
        dq = qc[:, :, None] - qc[:, None, :]
        de = ec[:, :, None] - ec[:, None, :]
        pair_ok = vc[:, :, None] & vc[:, None, :] & (dq > margin)
        w = torch.where(pair_ok, dq, torch.zeros_like(dq))
        w_sum = w.sum(dim=(1, 2))
        has_r = (ver_cnt[c0:c1] >= 2) & (w_sum > 0.0)
        rank_c = (w * F.softplus(-de)).sum(dim=(1, 2)) / w_sum.clamp_min(1e-6)
        has_rf = has_r.float()
        rank_sum = rank_sum + (rank_c * has_rf).sum()
        n_rank = n_rank + has_rf.sum()
    rank_loss = torch.where(n_rank > 0.0, rank_sum / n_rank.clamp_min(1.0), zero)

    tot = rank_loss + float(var_l2) * var_loss
    if return_parts:
        return tot, rank_loss, var_loss
    return tot


@torch.no_grad()
def gen_energy_sd(energy_g, grp, target_q=None):
    """Mean within-group standard deviation of `GenT2` `energy_g` across valid candidates
    (exact same per-group std convention as `e_sd` in `_accum_sharpness_chunk`)."""
    e = energy_g.detach().float()
    g_ids = grp.detach().long()
    valid_mask = torch.isfinite(e)
    if target_q is not None:
        valid_mask = valid_mask & torch.isfinite(target_q.detach().float())
    e_v = e[valid_mask]
    if e_v.numel() < 2:
        return 0.0
    g_v = g_ids[valid_mask]
    _, inv, counts = torch.unique(g_v, return_inverse=True, return_counts=True)
    n_groups = int(counts.numel())
    cnt_f = counts.float()
    sum_e = torch.zeros(n_groups, device=e.device, dtype=torch.float32).index_add_(0, inv, e_v)
    mean_e = sum_e / cnt_f.clamp_min(1.0)
    sq_diff = (e_v - mean_e[inv]).pow(2)
    sum_sq = torch.zeros(n_groups, device=e.device, dtype=torch.float32).index_add_(0, inv, sq_diff)
    has_g = counts >= 2
    n_ok = int(has_g.sum().item())
    if n_ok == 0:
        return 0.0
    sd_g = torch.sqrt(sum_sq[has_g] / (cnt_f[has_g] - 1.0))
    return float(sd_g.mean().item())


class GenCoreExport(nn.Module):
    """Fused Engine 1 (`gen_core.onnx`) static-shape ONNX export wrapper (LayerNorm/RMSNorm only).

    Inputs (10):
      - `tech_slots: f32[G, 24, 28]`
      - `gen_scal: f32[G, 28]`
      - `pool_h128: f16/f32[G, 5, 256]`
      - `hand_b: u8[G, 5, 4, 46]` (Op #1 = float cast BEFORE reshape!)
      - `board_mask: f32[G, 5]`
      - `global_scal: f32[G, 8]`
      - `grp: i32[M]`
      - `cand_delta: f32[M, 36]`
      - `z_override: f16/f32[G, 5, 64]` (post-`CurriedBoardEbm.z_next` override latent for Ply 3+ abstract nodes)
      - `use_z_override: f16/f32[G, 5, 1]` (`0.0` = `board_sum(pool_h128, hand_b)`, `1.0` = `z_override`)
    Outputs (8):
      - `techline_ctx: f16/f32[G, 64]`
      - `z_boards: f16/f32[G, 5, 64]`
      - `z_union: f16/f32[G, 64]`
      - `other_boards: f16/f32[G, 5, 64]`
      - `film_gb: f16/f32[G, 5, 96]`
      - `v_g1: f32[G]`
      - `energy_g: f32[M]`
      - `v_g2: f32[M]`
    """

    def __init__(self, techline_enc, board_sum, board_agg, gen_t1, gen_t2, post_film, fp16_io=True):
        super().__init__()
        self.techline_enc = techline_enc
        self.board_sum = board_sum
        self.board_agg = board_agg
        self.gen_t1 = gen_t1
        self.gen_t2 = gen_t2
        self.post_film = post_film
        self.fp16_io = bool(fp16_io)

    def forward(
        self, tech_slots, gen_scal, pool_h128, hand_b, board_mask, global_scal, grp, cand_delta,
        z_override, use_z_override,
    ):
        # OP #1 on UINT8 input BEFORE any Reshape/Transpose (TRT-10 UINT8 rule!)
        hand_f = hand_b.float()

        techline_ctx = self.techline_enc(tech_slots, gen_scal)  # [G, 64]

        pool_flat = pool_h128.float().reshape(-1, self.board_sum.pool_dim)
        hand_flat = hand_f.reshape(-1, L.SPELL_CHANNELS, L.NUM_SPELLS)
        z_raw = self.board_sum.forward_float(pool_flat, hand_flat).reshape(-1, B_MAX, D_EMB)
        u_ovr = use_z_override.float()
        z_sel = u_ovr * z_override.float() + (1.0 - u_ovr) * z_raw
        m3 = (board_mask.float() > 0.5).unsqueeze(-1)
        z_boards = torch.where(m3, z_sel, torch.zeros_like(z_sel))

        z_union, other_boards = self.board_agg.forward_with_loo(z_boards, board_mask)
        g_h, v_g1 = self.gen_t1(techline_ctx, z_union, gen_scal)
        energy_g, v_g2 = self.gen_t2(g_h, grp, cand_delta)

        # Broadcast [G, D] -> [G, B_MAX, D] via static unsqueeze+expand
        gs_b = global_scal.float().unsqueeze(1).expand(-1, B_MAX, -1)
        tc_b = techline_ctx.unsqueeze(1).expand(-1, B_MAX, -1)
        film_gb = self.post_film(gs_b, other_boards, tc_b)

        if self.fp16_io:
            return (
                techline_ctx.half(),
                z_boards.half(),
                z_union.half(),
                other_boards.half(),
                film_gb.half(),
                v_g1.float(),
                energy_g.float(),
                v_g2.float(),
            )
        return (
            techline_ctx.float(),
            z_boards.float(),
            z_union.float(),
            other_boards.float(),
            film_gb.float(),
            v_g1.float(),
            energy_g.float(),
            v_g2.float(),
        )


# =============================================================================
# 4. Engine 2: `CurriedBoardEbm`, `BoardProposalNet`, `BoardEbmExport`
# =============================================================================
class CurriedBoardEbm(nn.Module):
    """Pointwise continuous curried board model `T_theta(z_b[64], techline_ctx[64], e_b[3], c_b[3]) -> (logit_f, z'_b[64])`.

    - Structurally monotone Pareto-Dominance Survival CDF `F_theta = sigmoid(logit_f)`:
      Define ambition vector `u = (-m_b_adj, inc_me, -reb_opp)`.
      Uses a 2-layer positive-weight `tanh` monotone MLP (Sill 1998 / Daniels & Velikova 2010
      universal monotone approximator — capable of non-convex discrete-cost staircases, avoiding the
      convex-hull mirage of concave 1-layer softplus!) plus a strictly positive linear slope
      `- (softplus(lin_w_raw(ctx)) * u).sum(-1)`:
        `d(logit_f) / d(u_i) <= -lin_w_i < 0` strictly for all `i in {0, 1, 2}` and all inputs/weights!
      Equivalently:
        - Increasing `m_b_adj` (non-negative from max-doom baseline) strictly increases `F_theta`.
        - Increasing `inc_me` strictly decreases `F_theta`.
        - Increasing `reb_opp` strictly increases `F_theta`.
    - Direct `z'_b` prediction via 3-layer SwiGLU MLP + `LayerNorm(64)` (ZERO `z + delta` residual!).
    """

    def __init__(self, d_emb=D_EMB, mono_hidden=32, z_width=192, z_layers=3):
        super().__init__()
        self.d_emb = int(d_emb)
        self.mono_hidden = int(mono_hidden)

        # Context encoder for the monotone CDF head (independent of e_b!)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(2 * self.d_emb + NUM_REGIMES, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        # Direct positive-weight linear slope + 2-layer positive-weight tanh monotone MLP (universal!)
        # Sparse negative-shifted init on mono_w1/mono_w2 keeps softplus weights diverse & unsaturated at step 0.
        self.lin_w_raw = nn.Linear(128, 3)
        self.mono_w1 = nn.Parameter(torch.randn(self.mono_hidden, 3) * 2.0 - 2.0)
        self.mono_b1 = nn.Linear(128, self.mono_hidden)
        self.mono_w2 = nn.Parameter(torch.randn(self.mono_hidden, self.mono_hidden) * 1.5 - 2.0)
        self.mono_b2 = nn.Linear(128, self.mono_hidden)
        self.mono_w3_raw = nn.Linear(128, self.mono_hidden)
        self.mono_b0 = nn.Linear(128, 1)

        # Direct next-state embedding head g_theta (3-layer SwiGLU MLP -> LayerNorm(64), zero residual from z_b!)
        self.z_in = nn.Linear(2 * self.d_emb + 3 + NUM_REGIMES, int(z_width))
        self.z_blocks = nn.ModuleList([SwiGLUBlock(int(z_width), ffn_dim=int(z_width)) for _ in range(int(z_layers))])
        self.z_out = nn.Sequential(
            nn.LayerNorm(int(z_width)),
            nn.Linear(int(z_width), self.d_emb),
            nn.LayerNorm(self.d_emb),
        )

    def forward(self, z_b, techline_ctx, e_b, c_b):
        zb = z_b.float()
        tc = techline_ctx.float()
        eb = e_b.float()  # [N, 3] = [m_b_adj/10, inc_me/10, reb_opp/10]
        cb = c_b.float()  # [N, 3] one-hot regime

        # 1. Structurally monotone (non-concave!) logit_f wrt u = (-m_b_adj, +inc_me, -reb_opp)
        ctx = self.ctx_mlp(torch.cat([zb, tc, cb], dim=-1))
        u = torch.stack([-eb[:, 0], eb[:, 1], -eb[:, 2]], dim=-1)  # [N, 3]
        lin_w = F.softplus(self.lin_w_raw(ctx)) + 1.0e-4  # [N, 3] strictly > 0 even under FP32 saturation
        # 10x input scale puts normalized u/10 at natural 1-dollar / 1-GY threshold resolution!
        w1 = F.softplus(self.mono_w1) * 10.0  # [H_m, 3] > 0
        h1 = torch.tanh(F.linear(u, w1) + self.mono_b1(ctx))  # [N, H_m], strictly increasing in u
        scale = float(self.mono_hidden) ** -0.5
        w2 = F.softplus(self.mono_w2) * scale  # [H_m, H_m] > 0, O(1) variance -> zero step-0 tanh saturation
        h2 = torch.tanh(F.linear(h1, w2) + self.mono_b2(ctx))  # [N, H_m], strictly increasing in u, non-convex/non-concave!
        w3 = F.softplus(self.mono_w3_raw(ctx))  # [N, H_m] > 0
        b0 = self.mono_b0(ctx).squeeze(-1)
        logit_f = b0 - (lin_w * u).sum(dim=-1) - (w3 * h2).sum(dim=-1) * scale

        # 2. Direct z'_b prediction (zero z_b + delta skip!)
        zx = self.z_in(torch.cat([zb, tc, eb, cb], dim=-1))
        for blk in self.z_blocks:
            zx = blk(zx)
        z_next = self.z_out(zx)
        return logit_f, z_next


def pareto_cdf_loss(logit_f, target_y, visits, visit_n0=16.0):
    """Visit-confidence-weighted BCE loss for `CurriedBoardEbm`'s monotone Pareto CDF `F_theta`."""
    lf = logit_f.float()
    y = target_y.float()
    v = visits.float().clamp_min(0.0)
    w = v / (v + float(visit_n0))
    bce = F.binary_cross_entropy_with_logits(lf, y, reduction="none")
    return (w * bce).sum() / w.sum().clamp_min(1e-6)


def z_next_loss(z_next_pred, z_next_target, mask=None, mse_weight=0.5):
    """Grounded next-embedding loss: `1 - cos(z'_b, sg(z'_target)) + mse_weight * MSE`."""
    zp = z_next_pred.float()
    zt = z_next_target.detach().float()
    cos_err = 1.0 - F.cosine_similarity(zp, zt, dim=-1)
    mse_err = (zp - zt).pow(2).mean(dim=-1)
    per_row = cos_err + float(mse_weight) * mse_err
    if mask is None:
        return per_row.mean()
    m = mask.float()
    return (per_row * m).sum() / m.sum().clamp_min(1e-6)


class BoardProposalNet(nn.Module):
    """Factorized discrete categorical proposal `q_phi(c_b, m_b_adj, inc_b, reb_b | z_b, techline_ctx, m_eff_rem)`.

    Emits:
      - `logits_c: [N, 3]` (`c_b in {(0,0), (1,0), (0,1)}`)
      - `logits_m: [N, 3, 32]` (`m_b_adj in 0..31` conditioned on `c_b`, masking `m > m_eff_rem` to `-1e4`)
      - `logits_inc: [N, 3, 14]` (`inc_b in 0..13` conditioned on `c_b`)
      - `logits_reb: [N, 3, 16]` (`reb_b in 0..15` conditioned on `c_b`)
    """

    def __init__(
        self,
        d_emb=D_EMB,
        hidden=128,
        num_regimes=NUM_REGIMES,
        num_m_bins=NUM_M_BINS,
        num_inc_bins=NUM_INC_BINS,
        num_reb_bins=NUM_REB_BINS,
    ):
        super().__init__()
        self.d_emb = int(d_emb)
        self.num_regimes = int(num_regimes)
        self.num_m_bins = int(num_m_bins)
        self.num_inc_bins = int(num_inc_bins)
        self.num_reb_bins = int(num_reb_bins)
        self.in_proj = nn.Linear(2 * self.d_emb + 1, int(hidden))
        self.b1 = SwiGLUBlock(int(hidden), ffn_dim=int(hidden))
        self.b2 = SwiGLUBlock(int(hidden), ffn_dim=int(hidden))
        self.norm = nn.LayerNorm(int(hidden))
        self.head_c = nn.Linear(int(hidden), self.num_regimes)
        self.head_m = nn.Linear(int(hidden), self.num_regimes * self.num_m_bins)
        self.head_inc = nn.Linear(int(hidden), self.num_regimes * self.num_inc_bins)
        self.head_reb = nn.Linear(int(hidden), self.num_regimes * self.num_reb_bins)
        self.register_buffer("m_bins", torch.arange(self.num_m_bins, dtype=torch.float32).view(1, 1, -1), persistent=False)

    def forward(self, z_b, techline_ctx, m_eff_rem, mask_over_budget=True):
        zb = z_b.float()
        tc = techline_ctx.float()
        m_rem = m_eff_rem.float().reshape(-1, 1)
        x = self.in_proj(torch.cat([zb, tc, m_rem * 0.1], dim=-1))
        h = self.norm(self.b2(self.b1(x)))
        logits_c = self.head_c(h)
        logits_m = self.head_m(h).reshape(-1, self.num_regimes, self.num_m_bins)
        if mask_over_budget:
            m_cap = torch.clamp_min(m_rem, 0.0).unsqueeze(-1)  # [N, 1, 1]
            legal_m = self.m_bins <= (m_cap + 1e-4)
            logits_m = torch.where(legal_m, logits_m, torch.full_like(logits_m, -1.0e4))
        logits_inc = self.head_inc(h).reshape(-1, self.num_regimes, self.num_inc_bins)
        logits_reb = self.head_reb(h).reshape(-1, self.num_regimes, self.num_reb_bins)
        return logits_c, logits_m, logits_inc, logits_reb


def proposal_fkl_loss(
    logits_c,
    logits_m,
    logits_inc,
    logits_reb,
    target_c,
    target_m,
    target_inc,
    target_reb,
    weights=None,
    m_eff_rem=None,
):
    """Forward-KL (mode-covering weighted MLE) loss for factorized `BoardProposalNet`.

    Safely guards against over-budget targets (`target_m > floor(m_eff_rem)`) that would otherwise
    index `-1e4`-masked bins in `logits_m` and cause `+10,000` cross-entropy spikes: over-budget
    rows are masked out of the weighted average AND `tm` is clamped into a legal bin before CE.
    """
    tc = target_c.long()
    max_m_bin = logits_m.shape[-1] - 1
    tm_raw = target_m.long()
    tm = tm_raw.clamp(0, max_m_bin)
    ti = target_inc.long().clamp(0, logits_inc.shape[-1] - 1)
    tr = target_reb.long().clamp(0, logits_reb.shape[-1] - 1)
    row = torch.arange(tc.shape[0], device=tc.device)
    lm_row = logits_m.float()[row, tc]
    if m_eff_rem is not None:
        m_cap = torch.floor(m_eff_rem.float().reshape(-1).clamp_min(0.0) + 1e-4).long().clamp(0, max_m_bin)
        in_budget = (tm_raw >= 0) & (tm_raw <= m_cap)
        tm = torch.minimum(tm, m_cap)
    else:
        in_budget = (tm_raw >= 0) & (lm_row[row, tm] > -5000.0)
        tm = torch.where(in_budget, tm, torch.zeros_like(tm))
    nll = (
        F.cross_entropy(logits_c.float(), tc, reduction="none")
        + F.cross_entropy(lm_row, tm, reduction="none")
        + F.cross_entropy(logits_inc.float()[row, tc], ti, reduction="none")
        + F.cross_entropy(logits_reb.float()[row, tc], tr, reduction="none")
    )
    if weights is None:
        w = in_budget.float()
    else:
        w = weights.float().clamp_min(0.0) * in_budget.float()
    w_sum = w.sum()
    return torch.where(w_sum > 0.0, (w * nll).sum() / w_sum.clamp_min(1e-6), nll.sum() * 0.0)


class BoardEbmExport(nn.Module):
    """Fused Engine 2 (`board_ebm.onnx`) static-shape ONNX export wrapper (LayerNorm-only).

    Inputs (7):
      - `z_b_prop: f16/f32[N_p, 64]`
      - `tech_ctx_prop: f16/f32[N_p, 64]`
      - `m_eff_rem: f32[N_p, 1]`
      - `z_b_eval: f16/f32[N_e, 64]`
      - `tech_ctx_eval: f16/f32[N_e, 64]`
      - `e_b: f32[N_e, 3]`
      - `c_b: f32[N_e, 3]`
    Outputs (7):
      - `logits_c: f32[N_p, 3]`
      - `logits_m: f32[N_p, 3, 32]`
      - `logits_inc: f32[N_p, 3, 14]`
      - `logits_reb: f32[N_p, 3, 16]`
      - `feas_f: f32[N_e]`
      - `logit_f: f32[N_e]`
      - `z_next: f16/f32[N_e, 64]`
    """

    def __init__(self, board_ebm, board_prop, fp16_io=True):
        super().__init__()
        self.board_ebm = board_ebm
        self.board_prop = board_prop
        self.fp16_io = bool(fp16_io)

    def forward(self, z_b_prop, tech_ctx_prop, m_eff_rem, z_b_eval, tech_ctx_eval, e_b, c_b):
        lc, lm, li, lr = self.board_prop(z_b_prop, tech_ctx_prop, m_eff_rem)
        logit_f, z_next = self.board_ebm(z_b_eval, tech_ctx_eval, e_b, c_b)
        feas_f = torch.sigmoid(logit_f)
        z_out = z_next.half() if self.fp16_io else z_next.float()
        return lc.float(), lm.float(), li.float(), lr.float(), feas_f.float(), logit_f.float(), z_out


# =============================================================================
# 5. Split-Global Board Export Wrappers + Python Reference Adapter
# =============================================================================
class SplitGlobalTier1BoardExport(nn.Module):
    """Split-Global `tier1_board.onnx` wrapper:
      1. Canonicalizes global `rscal` indices `[0, 1, 4, 13, 14, 15, 16, 17]` (`sc_pos` `[0, 1, 4, 10..14]`)
         to constant `CANONICAL_MU_GLOB`, leaving `PosNetArb.stem` weights & frozen BN 100% untouched.
      2. Splits `w_scal_root` -> `w_scal_local` (zeroed on `GLOBAL_RSCAL_IDX`), emitting 100% board-local
         `r_bias_local[u, 48]`.
      3. Emits `pool_h128 = cat(GAP(h_trunk), GMP(h_trunk))` (`[u, 256]`) alongside `(yh_base, r_bias_local)`.
    """

    def __init__(self, trunk, t2, folded=None, fp16_out=True, fuse_gpool_se=True):
        super().__init__()
        self.inner = L.Tier1BoardExportArbFolded(
            trunk, t2, folded=folded, fp16_out=fp16_out, fuse_gpool_se=fuse_gpool_se
        )
        self.fp16_out = bool(fp16_out)
        self.ch = self.inner.ch
        self.trunk_ch = self.inner.trunk_ch
        dev = self.inner.w_scal_root.device
        local_mask, mu_full = _make_rscal_canon_buffers(self.inner.n_scalars, device=dev)
        nw_mask = torch.zeros(1, self.inner.n_scalars, dtype=torch.float32, device=dev)
        nw_mask[0, 5] = 1.0
        self.register_buffer("rscal_nw_mask", nw_mask, persistent=False)
        self.register_buffer("rscal_local_mask", local_mask, persistent=False)
        self.register_buffer("rscal_mu_glob", mu_full, persistent=False)
        # Zero out global scalar columns in w_scal_local (global part + 0.5*nw_money split moves to tier1_world_head's beta)
        self.register_buffer("w_scal_local", (self.inner.w_scal_root * local_mask).clone(), persistent=False)

    def forward(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro, rdur):
        # 1. Strip money difference 0.5*(r0 - r1) from rscal[5] (nw_diff -> board_nw_diff) IN-GRAPH
        #    (idempotent when r0 == r1, e.g. already canonicalized mu_glob!).
        # 2. Canonicalize global rscal channels -> constant mu_glob (zero ScatterElements!).
        nw_delta = 0.5 * (rscal[:, 0:1] - rscal[:, 1:2])
        rscal_board = rscal - nw_delta * self.rscal_nw_mask
        rscal_canon = rscal_board * self.rscal_local_mask + self.rscal_mu_glob

        rdur_cells = L.encode_dur_cells(
            rdur,
            self.inner.dur_flags_lut,
            self.inner.dur_num_scale,
            dtype=rscal_canon.dtype,
            dur_b0_lut=self.inner.dur_b0_lut,
            dur_b2_lut=self.inner.dur_b2_lut,
        )
        h_trunk, base28, reinf_stat = self.inner._forward_trunk_folded(
            rboard, rterr, rscal_canon, rreinf, rtbl, rt0_ctx, rnecro, rdur_cells
        )
        yh = F.conv2d(h_trunk, self.inner.w_h)
        yb = F.conv2d(base28, self.inner.w_base)
        yt = (F.linear(rt0_ctx, self.inner.w_t0_ctx) + self.inner.bn_bias).reshape(-1, self.ch, 1, 1)
        y_rdur = torch.matmul(rdur_cells, self.inner.w_rdur_t).transpose(1, 2).reshape(-1, self.ch, N, N)
        yh_base = yh + yb + yt + y_rdur

        r_bias_local = (
            F.linear(rscal_canon, self.w_scal_local)
            + F.linear(reinf_stat, self.inner.w_reinf_stat)
            + F.linear(rreinf.reshape(-1, L.MAX_ROSTER_SLOTS * 2), self.inner.w_reinf_ord)
        )

        # Post-cache trunk summary: [GAP(128), GMP(128)] -> [u, 256]
        k = (N, N)
        gap = F.avg_pool2d(h_trunk, k).reshape(-1, self.trunk_ch)
        gmp = F.max_pool2d(h_trunk, k).reshape(-1, self.trunk_ch)
        pool_h128 = torch.cat([gap, gmp], dim=1)

        if self.fp16_out:
            return yh_base.half(), r_bias_local.float(), pool_h128.half()
        return yh_base.float(), r_bias_local.float(), pool_h128.float()


class SplitGlobalTier1WorldHeadExport(nn.Module):
    """Split-Global `tier1_world_head.onnx` export wrapper with in-graph `PostCacheFiLM`:
      - Embeds exact FP32 `w_scal_global: f32[48, 8]` (with `include_nw_money_split=True`) and
        `PostCacheFiLM` (`copy.deepcopy(gen_bundle.post_film)`).
      - Accepts per-row `global_scal: f32[b, 8]` (row's own `rscal` globals) and
        `ctx_128: f16/f32[b, 128]` = `[other_boards_b (0..64), techline_ctx (64..128)]`
        (defaults to `0.0` when non-generaling).
      - Computes `film_gb = self.post_film(global_scal, ctx_128[:, :64], ctx_128[:, 64:])`
        **in-graph**, restoring `r_bias_local[pub_idx] + F.linear(global_scal, w_scal_global)`
        in FP32 and applying `yh_mod = h_pub[pub_idx] * (1 + tanh(gamma[b])) + beta[b]`.
      - Uses `ScaledSpellEncoder` (`2.0 / clamp_min(offer_total, 2.0)`).
      - Zero aliasing when multiple rows share `pub_idx` with distinct `(global_scal, ctx_128)`!
    """

    def __init__(self, t2, post_film, pos_value=True, folded=None, fuse_gpool_se=True, fp16_io=True):
        super().__init__()
        assert t2 is not None and bool(getattr(t2, "spells_enabled", False))
        assert post_film is not None, "SplitGlobalTier1WorldHeadExport requires post_film module"
        f = L.fold_t2_arb_weights(t2) if folded is None else folded
        dev = f["w_h"].device
        self.ch = int(f["w_h"].shape[0])
        assert int(post_film.ch) == self.ch and int(post_film.dim_post) == FILM_IN_DIM, (
            post_film.ch,
            self.ch,
            post_film.dim_post,
        )
        self.pos_value = bool(pos_value)
        self.fp16_io = bool(fp16_io)
        self.post_film = copy.deepcopy(post_film).to(dev)
        self.t2_spell_enc = ScaledSpellEncoder.from_legacy(t2.root_spell_encoder()).to(dev)
        self.world_rspell_channels = int(self.t2_spell_enc.spell_channels)
        self.register_buffer("w_spell_ctx", f["w_spell_ctx"].clone(), persistent=False)
        self.register_buffer(
            "w_scal_global_t",
            extract_w_scal_global(t2, folded=f, include_nw_money_split=True).T.contiguous().to(dev).clone(),
            persistent=True,
        )
        self.blocks = L.fuse_resblocks_for_export(t2.blocks) if fuse_gpool_se else copy.deepcopy(t2.blocks)
        self.vconv = copy.deepcopy(t2.vconv)
        col = 1 if self.pos_value else 0
        self.vfc, self.vhead_res = L._slice_vhead_col(t2.vfc, t2.vhead_res, col)

    def forward(self, h_pub, r_bias_local, pub_idx, rspell, global_scal, ctx_128):
        idx = pub_idx.long()
        yh = h_pub.index_select(0, idx).float()
        gs_f = global_scal.float()
        film_gb = self.post_film.forward_ctx128(gs_f, ctx_128)
        yh_mod = PostCacheFiLM.apply_to_yh_base(yh, film_gb, ch=self.ch)
        rb = r_bias_local.index_select(0, idx) + torch.matmul(gs_f, self.w_scal_global_t)
        t2_sp_ctx, _ = self.t2_spell_enc(rspell, dtype=rb.dtype)
        r_bias = (rb + F.linear(t2_sp_ctx, self.w_spell_ctx)).reshape(-1, self.ch, 1, 1)
        y = self.blocks(F.relu(yh_mod + r_bias))
        sv = self.vfc(self.vconv(y).flatten(1))
        if self.vhead_res is not None:
            sv = sv + self.vhead_res(y)
        return torch.sigmoid(sv.reshape(-1))


class SplitGlobalT2CompactStem(nn.Module):
    """Compact folded T2 stem with in-graph `PostCacheFiLM` (`global_scal: f32[B, 8]`,
    `ctx_128: f16/f32[B, 128] = [other_boards_b (0..64), techline_ctx (64..128)]`) and `ScaledSpellEncoder`.

    Computes `film_gb = self.post_film(global_scal, ctx_128[:, :64], ctx_128[:, 64:])` in-graph
    and applies `yh_mod = yh_base[hidx] * (1 + tanh(gamma[b])) + beta[b]` strictly on `yh_base`
    before summing `y_cell + ys + yr + ysp` (zero aliasing on shared `hidx`!).
    """

    def __init__(self, t2, post_film, folded=None, fp16_io=True):
        super().__init__()
        assert post_film is not None, "SplitGlobalT2CompactStem requires post_film module"
        self.inner = L.T2CompactStem(t2, folded=folded, fp16_io=fp16_io)
        self.ch = self.inner.ch
        self.n_scalars = self.inner.n_scalars
        self.d_unit_pad = self.inner.d_unit_pad
        self.spells_enabled = self.inner.spells_enabled
        self.fp16_io = bool(fp16_io)
        assert int(post_film.ch) == self.ch and int(post_film.dim_post) == FILM_IN_DIM, (
            post_film.ch,
            self.ch,
            post_film.dim_post,
        )
        self.post_film = copy.deepcopy(post_film).to(self.inner.w_scal_t.device)
        if self.spells_enabled:
            self.inner.spell_enc = ScaledSpellEncoder.from_legacy(self.inner.spell_enc)

    def forward(self, yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, global_scal, ctx_128, nspell=None, ndur=None):
        hi = hidx.long()
        ch = self.ch
        b_idx = self.inner.row_iota[: hidx.shape[0]]
        u_t0 = ut0_pack.index_select(0, hi)
        u_final_raw, u_reinf_raw, u_rest = torch.split(
            u_t0,
            [27 * ch, L.MAX_ROSTER_SLOTS * 2 * ch, L.MAX_ROSTER_SLOTS * (self.d_unit_pad + L.T0_SLOT_DIM + 2)],
            dim=1,
        )
        u_final = u_final_raw.reshape(-1, ch)
        fidx = (b_idx.unsqueeze(1) * 27 + nfinal.long()).reshape(-1)
        yf = u_final.index_select(0, fidx).reshape(-1, CELLS, ch).float()
        yfl = self.inner.flags_48_lut.index_select(0, nflags.long().reshape(-1)).reshape(-1, CELLS, ch)
        y_sum_cell = yf + yfl
        if self.spells_enabled:
            ndur_feat = L.encode_dur_cells(
                ndur,
                self.inner.dur_flags_lut,
                self.inner.dur_num_scale,
                dtype=torch.float32,
                dur_b0_lut=self.inner.dur_b0_lut,
                dur_b2_lut=self.inner.dur_b2_lut,
            )
            y_sum_cell = y_sum_cell + torch.matmul(ndur_feat, self.inner.w_ndur_t)
        y_cell = y_sum_cell.transpose(1, 2).reshape(-1, ch, N, N)

        # In-graph per-row FiLM strictly on gathered yh_base[hidx] (zero aliasing when rows share hidx!)
        yh_g = yh_base.index_select(0, hi).float()
        film_gb = self.post_film.forward_ctx128(global_scal, ctx_128)
        yh_mod = PostCacheFiLM.apply_to_yh_base(yh_g, film_gb, ch=ch)
        yh_cell = yh_mod + y_cell

        ys = torch.matmul(nscal.float(), self.inner.w_scal_t)
        ur = u_reinf_raw.reshape(-1, L.MAX_ROSTER_SLOTS * 2, ch).float()
        nreinf_f = nreinf.float()
        yr = torch.bmm(nreinf_f.reshape(-1, 1, L.MAX_ROSTER_SLOTS * 2), ur).reshape(-1, ch)
        if self.spells_enabled:
            spell_ctx, spell_h = self.inner.spell_enc(nspell, dtype=torch.float32)
            ysp = F.linear(spell_ctx, self.inner.w_spell_ctx)
            x = F.relu(yh_cell + (ys + yr + ysp).reshape(-1, ch, 1, 1))
            return x, u_rest, nreinf_f, spell_h
        x = F.relu(yh_cell + (ys + yr).reshape(-1, ch, 1, 1))
        return x, u_rest, nreinf_f


class SplitGlobalTier2Export(nn.Module):
    """Split-Global `tier2.onnx` export wrapper with in-graph `PostCacheFiLM`
    (`global_scal: f32[B, 8]` from lattice root turn-start `rscal`, `ctx_128: f16/f32[B, 128]`)
    and `ScaledSpellEncoder`."""

    def __init__(self, t2, post_film, folded=None, fuse_gpool_se=True, fp16_io=True, include_ehead=False, k_pack_v2=False):
        super().__init__()
        f = L.fold_t2_arb_weights(t2) if folded is None else folded
        self.base = L.Tier2ExportArbCompact(
            t2, folded=f, fuse_gpool_se=fuse_gpool_se, fp16_io=fp16_io, include_ehead=include_ehead,
            k_pack_v2=k_pack_v2,
        )
        self.ch = self.base.ch
        self.spells_enabled = self.base.spells_enabled
        self.fp16_io = bool(fp16_io)
        self.k_pack_v2 = bool(k_pack_v2)
        self.stem = SplitGlobalT2CompactStem(t2, post_film, folded=f, fp16_io=fp16_io)
        # Drop duplicate stem weights from inner base so exported graph has zero unused initializers
        self.base.stem = nn.Identity()

    def forward(self, yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, nspell, ndur, global_scal, ctx_128, k_pack):
        b = self.base
        ch = self.ch
        x, u_rest, nreinf_f, spell_h = self.stem(
            yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, global_scal, ctx_128, nspell=nspell, ndur=ndur
        )
        y = b.blocks(x)

        k_i64 = k_pack.long()
        stride_y = CELLS + 1
        if self.k_pack_v2:
            k_row = torch.div(k_i64, 2097152, rounding_mode="trunc")
            rem0 = k_i64 - k_row * 2097152
            k_slot = torch.div(rem0, 16384, rounding_mode="trunc")
            rem1 = rem0 - k_slot * 16384
            k_src_cell = torch.div(rem1, 128, rounding_mode="trunc")
            k_dst_cell = rem1 - k_src_cell * 128
            si = b.slot_lut_i32.index_select(0, k_slot).long()
            sf = b.slot_lut_f.index_select(0, k_slot)
            is_glob_c, sp_off_c, fixed_sp_c, use_src_sp_c = torch.split(si, 1, dim=1)
            is_glob = is_glob_c.reshape(-1)
            k_y_src_cell = k_src_cell * (1 - is_glob) + is_glob * CELLS
            k_src = k_row * stride_y + k_y_src_cell
            k_dst = k_row * stride_y + k_dst_cell
            k_sp_idx = k_row * L.MAX_ROSTER_SLOTS + sp_off_c.reshape(-1)
            use_src_sp = use_src_sp_c.reshape(-1)
            k_spell_id = fixed_sp_c.reshape(-1) * (1 - use_src_sp) + k_src_cell * use_src_sp
            k_spell_idx = k_row * L.NUM_SPELLS + k_spell_id
            k_mv_scale, k_sp_mask, k_spell_masks = torch.split(sf, [1, 1, 4], dim=1)
        else:
            k_row = torch.div(k_i64, 16384, rounding_mode="trunc")
            sc_idx = k_i64 - k_row * 16384
            ki = b.k_lut_i32.index_select(0, sc_idx).long()
            kf = b.k_lut_f.index_select(0, sc_idx)
            k_slot_c, k_yidx_c, k_dst_c, k_sp_off_c, k_spell_id_c = torch.split(ki, 1, dim=1)
            k_slot = k_slot_c.reshape(-1)
            k_src = k_row * stride_y + k_yidx_c.reshape(-1)
            k_dst = k_row * stride_y + k_dst_c.reshape(-1)
            k_sp_idx = k_row * L.MAX_ROSTER_SLOTS + k_sp_off_c.reshape(-1)
            k_spell_idx = k_row * L.NUM_SPELLS + k_spell_id_c.reshape(-1)
            k_mv_scale, k_sp_mask, k_spell_masks = torch.split(kf, [1, 1, 4], dim=1)
        y_cells = y.reshape(-1, ch, CELLS).transpose(1, 2)
        g_y = y.mean(dim=(2, 3))
        y_flat = torch.cat([y_cells, g_y.unsqueeze(1)], dim=1).reshape(-1, ch)

        y_src = y_flat.index_select(0, k_src)
        y_dst = y_flat.index_select(0, k_dst)

        wbk = b.wb_kid.index_select(0, k_slot)
        wk, bk_1 = torch.split(wbk, [ch, 1], dim=2)
        base_kv = (y_src.unsqueeze(1) * wk).sum(dim=-1) + bk_1.reshape(-1, 2)

        ps_k = b.w_src(y_src)
        pd_k = b.w_dst(y_dst)
        m2 = 2 * b.mv_dim
        sp_tot = b.d_unit_pad + b.sp_dim
        ps_mv, ps_sp = torch.split(ps_k, [m2, 2 * sp_tot], dim=1)
        mv_dot = (
            ps_mv.reshape(-1, 2, b.mv_dim) * pd_k.reshape(-1, 2, b.mv_dim)
        ).sum(dim=-1) * k_mv_scale

        n_tbl16 = L.MAX_ROSTER_SLOTS * b.d_unit_pad
        n_sfc = L.MAX_ROSTER_SLOTS * L.T0_SLOT_DIM
        n_stb = L.MAX_ROSTER_SLOTS * 2
        u_tbl_raw, u_sfc_raw, u_stb_raw = torch.split(u_rest.float(), [n_tbl16, n_sfc, n_stb], dim=1)
        tbl_flat = u_tbl_raw.reshape(-1, b.d_unit_pad)
        usfc = u_sfc_raw.reshape(-1, L.MAX_ROSTER_SLOTS, L.T0_SLOT_DIM)
        ustb_flat = u_stb_raw.reshape(-1, 2)

        slot_h = F.silu(usfc + F.linear(nreinf_f, b.fc_reinf_w))
        kb = b.kb_proj(slot_h).reshape(-1, 2 * b.sp_dim + 2)
        k_sp0, k_sp1, b_sp_raw = torch.split(kb, [b.sp_dim, b.sp_dim, 2], dim=1)
        sp_pack = torch.cat([tbl_flat, k_sp0, tbl_flat, k_sp1, b_sp_raw + ustb_flat], dim=1)
        sp_k = sp_pack.index_select(0, k_sp_idx)
        sp_feat, sp_bias = torch.split(sp_k, [2 * sp_tot, 2], dim=1)
        sp_dot = (
            (ps_sp.reshape(-1, 2, sp_tot) * sp_feat.reshape(-1, 2, sp_tot)).sum(dim=-1) + sp_bias
        ) * k_sp_mask

        tot = base_kv + mv_dot + sp_dot
        sq_all = b.w_spell_q(y_src).reshape(-1, 4, 2, b.spell_dim)
        q_sp_k = (sq_all * k_spell_masks.unsqueeze(2).unsqueeze(3)).sum(dim=1)
        kb_sp = b.spell_kb_proj(spell_h).reshape(-1, 2 * b.spell_dim + 8)
        kb_sp_k = kb_sp.index_select(0, k_spell_idx)
        k_sp_k, b_sp_k = torch.split(kb_sp_k, [2 * b.spell_dim, 8], dim=1)
        spell_dot = (
            (q_sp_k * k_sp_k.reshape(-1, 2, b.spell_dim)).sum(dim=-1)
            + (b_sp_k.reshape(-1, 4, 2) * k_spell_masks.unsqueeze(-1)).sum(dim=1)
        )
        tot = tot + spell_dot

        sv0 = b.vfc(b.vconv(y).flatten(1))
        if b.vhead_res is not None:
            sv0 = sv0 + b.vhead_res(y)
        sv0_1d = sv0.reshape(-1)
        tot_l, tot_v = torch.split(tot, 1, dim=1)
        vlog = tot_v.reshape(-1)
        if b.kid_adv:
            vlog = vlog + sv0_1d.index_select(0, k_row)
        kid_lv = torch.cat([tot_l, torch.sigmoid(vlog).unsqueeze(1)], dim=1)
        if self.fp16_io:
            kid_lv = kid_lv.half()
        v2 = torch.sigmoid(sv0_1d)
        if b.ehead is not None:
            return v2, kid_lv, b.ehead(y).reshape(-1)
        return v2, kid_lv


class SplitGlobalTier2EnergyExport(nn.Module):
    """Split-Global `tier2_energy.onnx` export wrapper with in-graph `PostCacheFiLM`
    (`global_scal: f32[B, 8]` from lattice root turn-start `rscal`, `ctx_128: f16/f32[B, 128]`)
    and `ScaledSpellEncoder`."""

    def __init__(self, t2, post_film, folded=None, fuse_gpool_se=True, fp16_io=True):
        super().__init__()
        f = L.fold_t2_arb_weights(t2) if folded is None else folded
        self.ch = int(t2.ch)
        self.fp16_io = bool(fp16_io)
        self.stem = SplitGlobalT2CompactStem(t2, post_film, folded=f, fp16_io=fp16_io)
        self.blocks = L.fuse_resblocks_for_export(t2.blocks) if fuse_gpool_se else copy.deepcopy(t2.blocks)
        self.vconv = copy.deepcopy(t2.vconv)
        self.vfc, self.vhead_res = L._slice_vhead_col(t2.vfc, t2.vhead_res, 0)
        self.ehead = copy.deepcopy(t2.ehead)

    def forward(self, yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, nspell, ndur, global_scal, ctx_128):
        x, _, _, _ = self.stem(
            yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, global_scal, ctx_128, nspell=nspell, ndur=ndur
        )
        y = self.blocks(x)
        sv0 = self.vfc(self.vconv(y).flatten(1))
        if self.vhead_res is not None:
            sv0 = sv0 + self.vhead_res(y)
        v2 = torch.sigmoid(sv0.reshape(-1))
        en = self.ehead(y).reshape(-1)
        return v2, en


class SplitGlobalT2Adapter(nn.Module):
    """Python training & verification wrapper over unmodified `T2NetArb` applying:
      - Offer-scaled spell encoding (`2.0 / clamp_min(offer_total, 2.0)`) directly via `t2.spell_enc`
        (zero parameter duplication — live gradients flow straight into `t2.spell_enc`!).
      - Per-row `film_gb: [B, 96]` strictly on post-BN `yh_base` before adding child/scalar/reinf/spell terms,
        matching `SplitGlobalTier1WorldHeadExport`, `SplitGlobalTier2Export`, and `SplitGlobalTier2EnergyExport`
        to `< 1e-6` even on mixed-context shared-trunk batches (`>= 2` distinct `film_gb` rows sharing one `hidx`).
    """

    def __init__(self, t2):
        super().__init__()
        self.t2 = t2

    def _bn_affine(self, dtype):
        norm = self.t2.inp[1]
        if isinstance(norm, nn.BatchNorm2d):
            scale = norm.weight.to(dtype=dtype) / torch.sqrt(norm.running_var.to(dtype=dtype) + norm.eps)
            shift = norm.bias.to(dtype=dtype) - norm.running_mean.to(dtype=dtype) * scale
        else:
            s_const = norm.scale.to(dtype=dtype) if hasattr(norm, "scale") else 1.0
            scale = (norm.gamma.to(dtype=dtype) * s_const).reshape(-1)
            shift = norm.beta.to(dtype=dtype).reshape(-1)
        if self.t2.inp[0].bias is not None:
            shift = shift + self.t2.inp[0].bias.to(dtype=dtype) * scale
        return scale, shift

    def compute_yh_base(self, h_trunk, base_p, t0_ctx, rdur=None):
        """Compute exact post-BN `yh_base: [U, ch, N, N]` matching `SplitGlobalTier1BoardExport`."""
        t2 = self.t2
        dt = h_trunk.dtype
        scale, shift = self._bn_affine(dt)
        w = t2.inp[0].weight.to(dtype=dt)
        c = h_trunk.shape[1]
        bp = t2.board_planes
        pre_base = (
            F.conv2d(h_trunk, w[:, :c])
            + F.conv2d(base_p.to(dtype=dt), w[:, c : c + bp])
            + F.linear(t0_ctx.to(dtype=dt), t2.ctx_to_inp.weight[:, : L.T0_CTX_DIM].to(dtype=dt)).reshape(-1, t2.ch, 1, 1)
        )
        if t2.spells_enabled and rdur is not None:
            pre_base = pre_base + t2.rdur_to_inp(
                L.encode_dur_planes(
                    rdur,
                    t2.dur_flags_lut,
                    t2.dur_num_scale,
                    dtype=dt,
                    dur_b0_lut=t2.dur_b0_lut,
                    dur_b2_lut=t2.dur_b2_lut,
                )
            )
        return pre_base * scale.reshape(1, t2.ch, 1, 1) + shift.reshape(1, t2.ch, 1, 1)

    def forward_root_logits_both(self, h_trunk, base_p, reinf_stat, rscal_local, rreinf, t0_ctx, pub_idx, rspell, global_scal, film_gb, rdur=None):
        """Root world-head raw logits `(v_node, v_pos)` in a single pass with explicit `global_scal: [b, 8]` and uniform `film_gb: [b, 96]`."""
        t2 = self.t2
        dt = h_trunk.dtype
        scale, _ = self._bn_affine(dt)
        idx = pub_idx.long()
        yh_base = self.compute_yh_base(h_trunk, base_p, t0_ctx, rdur=rdur)
        yh_mod = PostCacheFiLM.apply_to_yh_base(yh_base.index_select(0, idx), film_gb.to(dtype=dt), ch=t2.ch)

        w = t2.inp[0].weight.to(dtype=dt)
        c = h_trunk.shape[1]
        rscal_canon = canonicalize_rscal_global(rscal_local.to(dtype=dt), strip_money_from_nw=True)
        rscal_m = rscal_canon * t2.root_scal_mask.to(dtype=dt)
        local_mask, _ = _make_rscal_canon_buffers(t2.n_scalars, device=h_trunk.device)
        rscal_m = rscal_m * local_mask.to(dtype=dt)
        sc_all = torch.cat([rscal_m, reinf_stat.to(dtype=dt)], dim=1)
        y_sc = F.linear(sc_all, w[:, c + t2.t2_planes :, 0, 0])
        reinf_ord = t2.reinf_proj(rreinf.to(dtype=dt).reshape(-1, L.MAX_ROSTER_SLOTS * 2))
        y_ro = F.linear(reinf_ord, t2.ctx_to_inp.weight[:, L.T0_CTX_DIM :].to(dtype=dt))
        rb_local = (y_sc + y_ro) * scale.unsqueeze(0)

        w_scal_raw = w[:, c + t2.t2_planes : c + t2.t2_planes + t2.n_scalars, 0, 0] * t2.root_scal_mask.to(dtype=dt)
        g_idx = torch.tensor(GLOBAL_RSCAL_IDX, dtype=torch.long, device=h_trunk.device)
        w_glob = w_scal_raw.index_select(1, g_idx).clone()
        w_nw = w_scal_raw[:, 5]
        w_glob[:, 0] = w_glob[:, 0] + 0.5 * w_nw
        w_glob[:, 1] = w_glob[:, 1] - 0.5 * w_nw
        rb_glob = F.linear(global_scal.to(dtype=dt), w_glob * scale.unsqueeze(1))

        sp_ctx, _ = forward_scaled_spell_enc(t2.root_spell_encoder(), rspell, dtype=dt)
        y_sp = F.linear(sp_ctx, t2.spell_to_inp.weight.to(dtype=dt)) * scale.unsqueeze(0)
        r_bias = (rb_local.index_select(0, idx) + rb_glob + y_sp).reshape(-1, t2.ch, 1, 1)

        y = t2.blocks(F.relu(yh_mod + r_bias))
        if torch.is_autocast_enabled():
            with torch.amp.autocast(y.device.type, enabled=False):
                sv = t2._scalar_values(y.float())
        else:
            sv = t2._scalar_values(y)
        return sv[:, 0], sv[:, 1]

    def forward_root_logits(self, h_trunk, base_p, reinf_stat, rscal_local, rreinf, t0_ctx, pub_idx, rspell, global_scal, film_gb, rdur=None, pos_value=True):
        """Root world-head raw logit with explicit `global_scal: [b, 8]` and uniform `film_gb: [b, 96]`."""
        v_node, v_pos = self.forward_root_logits_both(
            h_trunk, base_p, reinf_stat, rscal_local, rreinf, t0_ctx, pub_idx, rspell,
            global_scal, film_gb, rdur=rdur,
        )
        return v_pos if pos_value else v_node

    def forward_root(self, h_trunk, base_p, reinf_stat, rscal_local, rreinf, t0_ctx, pub_idx, rspell, global_scal, film_gb, rdur=None, pos_value=True):
        """Root world-head probability `sigmoid(logit)` matching `SplitGlobalTier1WorldHeadExport`."""
        return torch.sigmoid(
            self.forward_root_logits(
                h_trunk, base_p, reinf_stat, rscal_local, rreinf, t0_ctx, pub_idx, rspell,
                global_scal, film_gb, rdur=rdur, pos_value=pos_value,
            )
        )

    def _forward_features_shared(
        self, h_trunk, base_p, t0_ctx, rtbl, hidx, nfinal, nflags, nreinf, nscal, film_gb,
        rnecro=None, rdur=None, ndur=None, nspell=None,
    ):
        t2 = self.t2
        dt = h_trunk.dtype
        scale, _ = self._bn_affine(dt)
        hi = hidx.long()
        yh_base = self.compute_yh_base(h_trunk, base_p, t0_ctx, rdur=rdur)
        yh_mod = PostCacheFiLM.apply_to_yh_base(yh_base.index_select(0, hi), film_gb.to(dtype=dt), ch=t2.ch)

        w = t2.inp[0].weight.to(dtype=dt)
        c = h_trunk.shape[1]
        rtbl_d = rtbl.to(dtype=dt)
        rn_d = rnecro.to(dtype=dt) if (t2.per_side_necro and rnecro is not None) else None
        child_p = L._arb_expand_child_planes(
            rtbl_d, hi, nfinal, nflags, t2.flags_lut, t2.necro_vec, t2.zombie_vec,
            d_unit=t2.d_unit, rnecro_roots=rn_d, flags_dim=t2.flags_dim,
        )
        y_child = F.conv2d(child_p, w[:, c + t2.board_planes : c + t2.t2_planes])
        if t2.spells_enabled and ndur is not None:
            y_child = y_child + t2.ndur_to_inp(
                L.encode_dur_planes(
                    ndur, t2.dur_flags_lut, t2.dur_num_scale, dtype=dt,
                    dur_b0_lut=t2.dur_b0_lut, dur_b2_lut=t2.dur_b2_lut,
                )
            )

        tbl_b = rtbl_d.index_select(0, hi)
        nreinf_d = nreinf.to(dtype=dt)
        reinf_stat = L._arb_reinf_stat(nreinf_d, tbl_b, d_unit=t2.d_unit)
        sc_all = torch.cat([nscal.to(dtype=dt), reinf_stat], dim=1)
        ys = F.linear(sc_all, w[:, c + t2.t2_planes :, 0, 0])
        reinf_ord = t2.reinf_proj(nreinf_d.reshape(-1, L.MAX_ROSTER_SLOTS * 2))
        yr = F.linear(reinf_ord, t2.ctx_to_inp.weight[:, L.T0_CTX_DIM :].to(dtype=dt))
        sp_ctx, spell_h = forward_scaled_spell_enc(t2.spell_enc, nspell, dtype=dt)
        ysp = F.linear(sp_ctx, t2.spell_to_inp.weight.to(dtype=dt))

        y_rest = (y_child + (ys + yr + ysp).reshape(-1, t2.ch, 1, 1)) * scale.reshape(1, t2.ch, 1, 1)
        y = t2.blocks(F.relu(yh_mod + y_rest))
        return y, spell_h, tbl_b

    def forward_energy_factored(
        self, h_roots, base_p_roots, t0_ctx_roots, rtbl_roots, grp, nfinal, nflags, nscal, nreinf,
        film_gb_roots, rnecro_roots=None, rdur_roots=None, nspell=None, ndur=None, detach=False,
    ):
        """Root-factored energy scalar `[M]` for `M` children sharing `G` roots via `grp`, applying
        per-root `film_gb_roots[G, 96]` once per root onto `yh_base` (exact match to `SplitGlobalTier2EnergyExport`)."""
        t2 = self.t2
        dt = h_roots.dtype
        with torch.set_grad_enabled((not detach) and torch.is_grad_enabled()):
            scale, _ = self._bn_affine(dt)
            yh_base_r = self.compute_yh_base(h_roots, base_p_roots, t0_ctx_roots, rdur=rdur_roots)
            yh_mod_r = PostCacheFiLM.apply_to_yh_base(yh_base_r, film_gb_roots.to(dtype=dt), ch=t2.ch)

            w = t2.inp[0].weight.to(dtype=dt)
            c = h_roots.shape[1]
            rtbl_r = rtbl_roots.to(dtype=dt)
            rn_r = rnecro_roots.to(dtype=dt) if (t2.per_side_necro and rnecro_roots is not None) else None
            child_p = L._arb_expand_child_planes(
                rtbl_r, grp, nfinal, nflags, t2.flags_lut, t2.necro_vec, t2.zombie_vec,
                d_unit=t2.d_unit, rnecro_roots=rn_r, flags_dim=t2.flags_dim,
            )
            y_child = F.conv2d(child_p, w[:, c + t2.board_planes : c + t2.t2_planes])
            if t2.spells_enabled and ndur is not None:
                y_child = y_child + t2.ndur_to_inp(
                    L.encode_dur_planes(
                        ndur, t2.dur_flags_lut, t2.dur_num_scale, dtype=dt,
                        dur_b0_lut=t2.dur_b0_lut, dur_b2_lut=t2.dur_b2_lut,
                    )
                )
            tbl_c = rtbl_r.index_select(0, grp)
            nreinf_d = nreinf.to(dtype=dt)
            reinf_stat = L._arb_reinf_stat(nreinf_d, tbl_c, d_unit=t2.d_unit)
            sc_all = torch.cat([nscal.to(dtype=dt), reinf_stat], dim=1)
            ys = F.linear(sc_all, w[:, c + t2.t2_planes :, 0, 0])
            reinf_ord = t2.reinf_proj(nreinf_d.reshape(-1, L.MAX_ROSTER_SLOTS * 2))
            yr = F.linear(reinf_ord, t2.ctx_to_inp.weight[:, L.T0_CTX_DIM :].to(dtype=dt))
            sp_ctx, _ = forward_scaled_spell_enc(t2.spell_enc, nspell, dtype=dt)
            ysp = F.linear(sp_ctx, t2.spell_to_inp.weight.to(dtype=dt))

            y_rest = (y_child + (ys + yr + ysp).reshape(-1, t2.ch, 1, 1)) * scale.reshape(1, t2.ch, 1, 1)
            y = t2.blocks(F.relu(yh_mod_r.index_select(0, grp) + y_rest))
        if detach:
            y = y.detach()
        if torch.is_autocast_enabled():
            with torch.amp.autocast(y.device.type, enabled=False):
                return t2.ehead(y.float()).squeeze(1)
        return t2.ehead(y).squeeze(1)

    def forward_t2_dense(
        self, h_trunk, base_p, t0_ctx, t0_slot, rtbl, hidx, nfinal, nflags, nreinf, nscal, film_gb,
        rnecro=None, rdur=None, ndur=None, nspell=None, need_ehead=False,
    ):
        """Dense T2 logits `(logit[B, CELLS*SLOTS], vlog[B, CELLS*SLOTS], v2_logit[B], energy_or_none)`."""
        t2 = self.t2
        hi = hidx.long()
        y, spell_h, tbl_b = self._forward_features_shared(
            h_trunk, base_p, t0_ctx, rtbl, hidx, nfinal, nflags, nreinf, nscal, film_gb,
            rnecro=rnecro, rdur=rdur, ndur=ndur, nspell=nspell,
        )
        t2.last_y = y
        SLOTS = t2.lv_slots
        out = t2.kid(y)
        logit = out[:, :SLOTS].reshape(-1, SLOTS, CELLS).transpose(1, 2)
        vlog = out[:, SLOTS:].reshape(-1, SLOTS, CELLS).transpose(1, 2)
        sp, sv_sp = t2.spawn_gather(y, tbl_b, t0_slot.index_select(0, hi), nreinf)
        if t2.move_gather is not None:
            dp, dv = t2.move_gather(y)
            logit_parts = [
                logit[:, :, : L.LV_MOVE_OFF],
                logit[:, :, L.LV_MOVE_OFF : L.LV_MOVE_OFF + 37] + dp,
                logit[:, :, L.LV_SPAWN_OFF : L.LV_SPAWN_SLOT0_ARB],
                logit[:, :, L.LV_SPAWN_SLOT0_ARB : L.LV_EXILE_SLOT_ARB] + sp,
                logit[:, :, L.LV_EXILE_SLOT_ARB : L.LV_EXILE_SLOT_ARB + 1] + dp[:, :, 0:1],
            ]
            vlog_parts = [
                vlog[:, :, : L.LV_MOVE_OFF],
                vlog[:, :, L.LV_MOVE_OFF : L.LV_MOVE_OFF + 37] + dv,
                vlog[:, :, L.LV_SPAWN_OFF : L.LV_SPAWN_SLOT0_ARB],
                vlog[:, :, L.LV_SPAWN_SLOT0_ARB : L.LV_EXILE_SLOT_ARB] + sv_sp,
                vlog[:, :, L.LV_EXILE_SLOT_ARB : L.LV_EXILE_SLOT_ARB + 1] + dv[:, :, 0:1],
            ]
        else:
            logit_parts = [
                logit[:, :, : L.LV_SPAWN_SLOT0_ARB],
                logit[:, :, L.LV_SPAWN_SLOT0_ARB : L.LV_EXILE_SLOT_ARB] + sp,
                logit[:, :, L.LV_EXILE_SLOT_ARB : L.LV_EXILE_SLOT_ARB + 1],
            ]
            vlog_parts = [
                vlog[:, :, : L.LV_SPAWN_SLOT0_ARB],
                vlog[:, :, L.LV_SPAWN_SLOT0_ARB : L.LV_EXILE_SLOT_ARB] + sv_sp,
                vlog[:, :, L.LV_EXILE_SLOT_ARB : L.LV_EXILE_SLOT_ARB + 1],
            ]

        g_y = y.mean(dim=(2, 3))
        if SLOTS > L.LV_SLOTS_SPELLS_K98:
            dur_p, dur_v, card_p, card_v, cs_dur_p, cs_dur_v = t2.spell_gather(
                y, g_y, spell_h, extra_spatial=True
            )
        else:
            dur_p, dur_v, card_p, card_v = t2.spell_gather(y, g_y, spell_h)
            cs_dur_p = cs_dur_v = None
        logit_parts.append(logit[:, :, L.LV_EXILE_SLOT_ARB + 1 : L.LV_END_DUR_DONE_SLOT])
        vlog_parts.append(vlog[:, :, L.LV_EXILE_SLOT_ARB + 1 : L.LV_END_DUR_DONE_SLOT])
        logit_parts.append(
            logit[:, :, L.LV_END_DUR_DONE_SLOT : L.LV_END_DUR_DONE_SLOT + 1].mean(dim=1, keepdim=True).expand(-1, CELLS, -1)
        )
        vlog_parts.append(
            vlog[:, :, L.LV_END_DUR_DONE_SLOT : L.LV_END_DUR_DONE_SLOT + 1].mean(dim=1, keepdim=True).expand(-1, CELLS, -1)
        )
        logit_parts.append(logit[:, :, L.LV_END_DUR_CAT4A_BASE : L.LV_END_DUR_DRAIN_SLOT] + dur_p[:, :, :10])
        vlog_parts.append(vlog[:, :, L.LV_END_DUR_CAT4A_BASE : L.LV_END_DUR_DRAIN_SLOT] + dur_v[:, :, :10])
        logit_parts.append(
            logit[:, :, L.LV_END_DUR_DRAIN_SLOT : L.LV_END_DUR_DRAIN_SLOT + 1].mean(dim=1, keepdim=True).expand(-1, CELLS, -1)
            + dur_p[:, :, 10:11]
        )
        vlog_parts.append(
            vlog[:, :, L.LV_END_DUR_DRAIN_SLOT : L.LV_END_DUR_DRAIN_SLOT + 1].mean(dim=1, keepdim=True).expand(-1, CELLS, -1)
            + dur_v[:, :, 10:11]
        )
        logit_parts.append(logit[:, :, L.LV_END_DUR_CAT4C_BASE : L.LV_SETTLE_USE_MANA_WELL_SLOT] + dur_p[:, :, 11:17])
        vlog_parts.append(vlog[:, :, L.LV_END_DUR_CAT4C_BASE : L.LV_SETTLE_USE_MANA_WELL_SLOT] + dur_v[:, :, 11:17])
        logit_parts.append(
            logit[:, :, L.LV_SETTLE_USE_MANA_WELL_SLOT : L.LV_SETTLE_DISCARD_SPELL_SLOT].mean(dim=1, keepdim=True).expand(-1, CELLS, -1)
        )
        vlog_parts.append(
            vlog[:, :, L.LV_SETTLE_USE_MANA_WELL_SLOT : L.LV_SETTLE_DISCARD_SPELL_SLOT].mean(dim=1, keepdim=True).expand(-1, CELLS, -1)
        )
        card_end = L.LV_SETTLE_ALT_CARD_SLOT + 1
        logit_parts.append(
            logit[:, :, L.LV_SETTLE_DISCARD_SPELL_SLOT:card_end].mean(dim=1, keepdim=True).expand(-1, CELLS, -1) + card_p
        )
        vlog_parts.append(
            vlog[:, :, L.LV_SETTLE_DISCARD_SPELL_SLOT:card_end].mean(dim=1, keepdim=True).expand(-1, CELLS, -1) + card_v
        )
        if SLOTS > L.LV_SLOTS_SPELLS_K98:
            cs_end = min(SLOTS, L.LV_SLOTS_SPELLS_K104)
            logit_parts.append(logit[:, :, L.LV_SLOTS_SPELLS_K98:cs_end] + cs_dur_p)
            vlog_parts.append(vlog[:, :, L.LV_SLOTS_SPELLS_K98:cs_end] + cs_dur_v)
            if SLOTS > L.LV_SLOTS_SPELLS_K104:
                logit_parts.append(logit[:, :, L.LV_SLOTS_SPELLS_K104:SLOTS])
                vlog_parts.append(vlog[:, :, L.LV_SLOTS_SPELLS_K104:SLOTS])

        logit_d = torch.cat(logit_parts, dim=2).reshape(-1, CELLS * SLOTS)
        vlog_d = torch.cat(vlog_parts, dim=2).reshape(-1, CELLS * SLOTS)
        if torch.is_autocast_enabled():
            with torch.amp.autocast(y.device.type, enabled=False):
                yf = y.float()
                sv = t2._scalar_values(yf)
                en = t2.ehead(yf).reshape(-1) if need_ehead else None
        else:
            sv = t2._scalar_values(y)
            en = t2.ehead(y).reshape(-1) if need_ehead else None
        v2_logit = sv[:, 0]
        if t2.kid_adv:
            vlog_d = vlog_d.float() + v2_logit.detach().float()[:, None]
        return logit_d, vlog_d, v2_logit, en

    def forward_t2(
        self, h_trunk, base_p, t0_ctx, t0_slot, rtbl, hidx, nfinal, nflags, nreinf, nscal, film_gb, kid,
        rnecro=None, rdur=None, ndur=None, nspell=None,
    ):
        """Evaluate T2 `(v2, kid_logit, kid_val, energy)` with shared trunks & per-row `film_gb`."""
        logit_d, vlog_d, v2_logit, en = self.forward_t2_dense(
            h_trunk, base_p, t0_ctx, t0_slot, rtbl, hidx, nfinal, nflags, nreinf, nscal, film_gb,
            rnecro=rnecro, rdur=rdur, ndur=ndur, nspell=nspell, need_ehead=True,
        )
        k_lg = logit_d.reshape(-1).index_select(0, kid.long())
        k_vl = vlog_d.reshape(-1).index_select(0, kid.long())
        return torch.sigmoid(v2_logit), k_lg, torch.sigmoid(k_vl), en


# =============================================================================
# 6. GeneralingBundle & ONNX Export Helpers (All 6 ONNX Graphs)
# =============================================================================
class GeneralingBundle(nn.Module):
    """All brand-new Generaling & Multi-Board neural modules (100% LayerNorm / RMSNorm, zero BatchNorm)."""

    def __init__(self, ch_t2=FILM_CH, trunk_ch=128, spell_enc_init=None):
        super().__init__()
        self.post_film = PostCacheFiLM(dim_post=FILM_IN_DIM, ch=int(ch_t2))
        self.techline_enc = TechlineEncoder()
        self.board_sum = BoardSummarizer(pool_dim=2 * int(trunk_ch), out_dim=D_EMB, spell_enc=spell_enc_init)
        self.board_agg = BoardAgg(d_emb=D_EMB, b_max=B_MAX)
        self.gen_t1 = GenT1Head(d_emb=D_EMB, scal_dim=GEN_SCAL_DIM, out_dim=GEN_T1_DIM)
        self.gen_t2 = GenT2Net(g_dim=GEN_T1_DIM, delta_dim=CAND_DELTA_DIM, width=192, layers=3)
        self.board_ebm = CurriedBoardEbm(d_emb=D_EMB)
        self.board_prop = BoardProposalNet(d_emb=D_EMB)
        assert_no_batchnorm(self, "GeneralingBundle")


def export_gen_core_onnx(bundle, out_path, dev="cpu", fp16_io=True):
    """Export fused Engine 1 (`gen_core.onnx`, opset 17, float-cast Op #1 on `hand_b`, `uint8_init == 0`)."""
    bundle.eval()
    g, m = 2, 4
    io_dt = torch.float16 if fp16_io else torch.float32
    mod = GenCoreExport(
        bundle.techline_enc,
        bundle.board_sum,
        bundle.board_agg,
        bundle.gen_t1,
        bundle.gen_t2,
        bundle.post_film,
        fp16_io=fp16_io,
    ).to(dev).eval()
    inputs = (
        torch.zeros(g, MAX_TECHLINE, TECH_SLOT_DIM, dtype=torch.float32, device=dev),
        torch.zeros(g, GEN_SCAL_DIM, dtype=torch.float32, device=dev),
        torch.zeros(g, B_MAX, bundle.board_sum.pool_dim, dtype=io_dt, device=dev),
        torch.zeros(g, B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS, dtype=torch.uint8, device=dev),
        torch.ones(g, B_MAX, dtype=torch.float32, device=dev),
        torch.zeros(g, GLOBAL_SCAL_DIM, dtype=torch.float32, device=dev),
        torch.arange(m, dtype=torch.int32, device=dev) % g,
        torch.zeros(m, CAND_DELTA_DIM, dtype=torch.float32, device=dev),
        torch.zeros(g, B_MAX, D_EMB, dtype=io_dt, device=dev),
        torch.zeros(g, B_MAX, 1, dtype=io_dt, device=dev),
    )
    in_names = [
        "tech_slots", "gen_scal", "pool_h128", "hand_b", "board_mask",
        "global_scal", "grp", "cand_delta", "z_override", "use_z_override",
    ]
    out_names = ["techline_ctx", "z_boards", "z_union", "other_boards", "film_gb", "v_g1", "energy_g", "v_g2"]
    dyn = {
        "tech_slots": {0: "g"},
        "gen_scal": {0: "g"},
        "pool_h128": {0: "g"},
        "hand_b": {0: "g"},
        "board_mask": {0: "g"},
        "global_scal": {0: "g"},
        "grp": {0: "m"},
        "cand_delta": {0: "m"},
        "z_override": {0: "g"},
        "use_z_override": {0: "g"},
        "techline_ctx": {0: "g"},
        "z_boards": {0: "g"},
        "z_union": {0: "g"},
        "other_boards": {0: "g"},
        "film_gb": {0: "g"},
        "v_g1": {0: "g"},
        "energy_g": {0: "m"},
        "v_g2": {0: "m"},
    }
    torch.onnx.export(
        mod, inputs, out_path, input_names=in_names, output_names=out_names,
        dynamic_axes=dyn, opset_version=17, dynamo=False,
    )
    L._check_onnx_no_uint8_init(out_path)
    return mod


def export_board_ebm_onnx(bundle, out_path, dev="cpu", fp16_io=True):
    """Export fused Engine 2 (`board_ebm.onnx`, opset 17, `uint8_init == 0`)."""
    bundle.eval()
    np_, ne_ = 2, 4
    io_dt = torch.float16 if fp16_io else torch.float32
    mod = BoardEbmExport(bundle.board_ebm, bundle.board_prop, fp16_io=fp16_io).to(dev).eval()
    inputs = (
        torch.zeros(np_, D_EMB, dtype=io_dt, device=dev),
        torch.zeros(np_, D_EMB, dtype=io_dt, device=dev),
        torch.full((np_, 1), 8.0, dtype=torch.float32, device=dev),
        torch.zeros(ne_, D_EMB, dtype=io_dt, device=dev),
        torch.zeros(ne_, D_EMB, dtype=io_dt, device=dev),
        torch.zeros(ne_, 3, dtype=torch.float32, device=dev),
        torch.tensor([[1.0, 0.0, 0.0]] * ne_, dtype=torch.float32, device=dev),
    )
    in_names = ["z_b_prop", "tech_ctx_prop", "m_eff_rem", "z_b_eval", "tech_ctx_eval", "e_b", "c_b"]
    out_names = ["logits_c", "logits_m", "logits_inc", "logits_reb", "feas_f", "logit_f", "z_next"]
    dyn = {
        "z_b_prop": {0: "np"},
        "tech_ctx_prop": {0: "np"},
        "m_eff_rem": {0: "np"},
        "z_b_eval": {0: "ne"},
        "tech_ctx_eval": {0: "ne"},
        "e_b": {0: "ne"},
        "c_b": {0: "ne"},
        "logits_c": {0: "np"},
        "logits_m": {0: "np"},
        "logits_inc": {0: "np"},
        "logits_reb": {0: "np"},
        "feas_f": {0: "ne"},
        "logit_f": {0: "ne"},
        "z_next": {0: "ne"},
    }
    torch.onnx.export(
        mod, inputs, out_path, input_names=in_names, output_names=out_names,
        dynamic_axes=dyn, opset_version=17, dynamo=False,
    )
    L._check_onnx_no_uint8_init(out_path)
    return mod


def export_split_global_board_onnx(
    trunk, t2, out_dir, post_film=None, dev="cpu", pos_value=True, folded=None, fp16_io=True, k_pack_v2=None
):
    """Export the 4 Split-Global ONNX graphs (`tier1_board.onnx`, `tier1_world_head.onnx`,
    `tier2.onnx`, `tier2_energy.onnx`) into `out_dir` with in-graph `PostCacheFiLM`
    (`global_scal: f32[b, 8]`, `ctx_128: f16/f32[b, 128]`), verifying `_check_onnx_no_uint8_init` on all 4."""
    if post_film is None:
        raise ValueError("export_split_global_board_onnx requires post_film module (e.g. gen_bundle.post_film)")
    trunk.eval()
    t2.eval()
    post_film.eval()
    f_w = L.fold_t2_arb_weights(t2) if folded is None else folded
    u, b, t_k = 4, 8, 16
    ch = int(t2.ch)
    d_unit = int(t2.d_unit)
    ns = int(t2.n_scalars)
    world_rspell_channels = int(getattr(t2, "world_rspell_channels", L.SPELL_CHANNELS))
    if k_pack_v2 is None:
        k_pack_v2 = (int(t2.lv_slots) >= L.LV_SLOTS_SPELLS_K108)
    else:
        k_pack_v2 = bool(k_pack_v2)
    io_dt = torch.float16 if fp16_io else torch.float32
    pack_dim = L.ut0_pack_dim(ch, d_unit=d_unit)

    t1b_path = os.path.join(out_dir, "tier1_board.onnx")
    t1w_path = os.path.join(out_dir, "tier1_world_head.onnx")
    t2_path = os.path.join(out_dir, "tier2.onnx")
    t2e_path = os.path.join(out_dir, "tier2_energy.onnx")

    # 1. tier1_board.onnx
    t1b_mod = SplitGlobalTier1BoardExport(trunk, t2, folded=f_w, fp16_out=fp16_io).to(dev).eval()
    t1b_in = (
        torch.zeros(u, CELLS, dtype=torch.int32, device=dev),
        torch.zeros(u, CELLS, dtype=torch.int32, device=dev),
        torch.zeros(u, ns, dtype=torch.float32, device=dev),
        torch.zeros(u, L.MAX_ROSTER_SLOTS, 2, dtype=torch.float32, device=dev),
        torch.zeros(u, L.MAX_ROSTER_SLOTS, d_unit, dtype=torch.float32, device=dev),
        torch.zeros(u, L.T0_CTX_DIM, dtype=torch.float32, device=dev),
        torch.zeros(u, 2, d_unit, dtype=torch.float32, device=dev),
        torch.zeros(u, CELLS, L.DUR_BYTES, dtype=torch.uint8, device=dev),
    )
    t1b_names = ["rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx", "rnecro", "rdur"]
    t1b_dyn = {nm: {0: "u"} for nm in t1b_names} | {"h": {0: "u"}, "r_bias_local": {0: "u"}, "pool_h128": {0: "u"}}
    torch.onnx.export(
        t1b_mod, t1b_in, t1b_path, input_names=t1b_names, output_names=["h", "r_bias_local", "pool_h128"],
        dynamic_axes=t1b_dyn, opset_version=17, dynamo=False,
    )

    # 2. tier1_world_head.onnx (embeds FP32 w_scal_global + PostCacheFiLM; takes global_scal[b, 8] & ctx_128[b, 128])
    t1w_mod = SplitGlobalTier1WorldHeadExport(
        t2, post_film, pos_value=pos_value, folded=f_w, fp16_io=fp16_io
    ).to(dev).eval()
    t1w_in = (
        torch.zeros(u, ch, N, N, dtype=io_dt, device=dev),
        torch.zeros(u, ch, dtype=torch.float32, device=dev),
        (torch.arange(b, dtype=torch.int32, device=dev) % u),
        torch.zeros(b, world_rspell_channels, L.NUM_SPELLS, dtype=torch.uint8, device=dev),
        torch.zeros(b, GLOBAL_SCAL_DIM, dtype=torch.float32, device=dev),
        torch.zeros(b, GEN_CTX_DIM, dtype=io_dt, device=dev),
    )
    t1w_names = ["h_pub", "r_bias_local", "pub_idx", "rspell", "global_scal", "ctx_128"]
    t1w_dyn = {
        "h_pub": {0: "u"},
        "r_bias_local": {0: "u"},
        "pub_idx": {0: "b"},
        "rspell": {0: "b"},
        "global_scal": {0: "b"},
        "ctx_128": {0: "b"},
        "v1": {0: "b"},
    }
    torch.onnx.export(
        t1w_mod, t1w_in, t1w_path, input_names=t1w_names, output_names=["v1"],
        dynamic_axes=t1w_dyn, opset_version=17, dynamo=False,
    )

    # 3. tier2.onnx (embeds PostCacheFiLM; takes per-row global_scal[b, 8] & ctx_128[b, 128])
    t2_mod = SplitGlobalTier2Export(
        t2, post_film, folded=f_w, fp16_io=fp16_io, include_ehead=False, k_pack_v2=k_pack_v2
    ).to(dev).eval()
    t2_common = (
        torch.zeros(u, ch, N, N, dtype=io_dt, device=dev),
        torch.zeros(u, pack_dim, dtype=io_dt, device=dev),
        (torch.arange(b, dtype=torch.int32, device=dev) % u),
        torch.zeros(b, CELLS, dtype=torch.uint8, device=dev),
        torch.zeros(b, CELLS, dtype=torch.uint8, device=dev),
        torch.zeros(b, L.MAX_ROSTER_SLOTS, 2, dtype=torch.uint8, device=dev),
        torch.zeros(b, ns, dtype=io_dt, device=dev),
        torch.zeros(b, L.SPELL_CHANNELS, L.NUM_SPELLS, dtype=torch.uint8, device=dev),
        torch.zeros(b, CELLS, L.DUR_BYTES, dtype=torch.uint8, device=dev),
        torch.zeros(b, GLOBAL_SCAL_DIM, dtype=torch.float32, device=dev),
        torch.zeros(b, GEN_CTX_DIM, dtype=io_dt, device=dev),
    )
    k_pack_d = torch.zeros(t_k, dtype=torch.int32, device=dev)
    t2_common_names = [
        "yh_base", "ut0_pack", "hidx", "nfinal", "nflags", "nreinf", "nscal", "nspell", "ndur",
        "global_scal", "ctx_128",
    ]
    t2_common_dyn = {
        "yh_base": {0: "u"},
        "ut0_pack": {0: "u"},
        "hidx": {0: "b"},
        "nfinal": {0: "b"},
        "nflags": {0: "b"},
        "nreinf": {0: "b"},
        "nscal": {0: "b"},
        "nspell": {0: "b"},
        "ndur": {0: "b"},
        "global_scal": {0: "b"},
        "ctx_128": {0: "b"},
    }
    torch.onnx.export(
        t2_mod, t2_common + (k_pack_d,), t2_path,
        input_names=t2_common_names + ["k_pack"],
        output_names=["v2", "kid_lv"],
        dynamic_axes=t2_common_dyn | {"k_pack": {0: "t"}, "v2": {0: "b"}, "kid_lv": {0: "t"}},
        opset_version=17, dynamo=False,
    )

    # 4. tier2_energy.onnx (embeds PostCacheFiLM; takes per-row global_scal[b, 8] & ctx_128[b, 128])
    t2e_mod = SplitGlobalTier2EnergyExport(t2, post_film, folded=f_w, fp16_io=fp16_io).to(dev).eval()
    torch.onnx.export(
        t2e_mod, t2_common, t2e_path,
        input_names=t2_common_names,
        output_names=["v2", "energy"],
        dynamic_axes=t2_common_dyn | {"v2": {0: "b"}, "energy": {0: "b"}},
        opset_version=17, dynamo=False,
    )

    for p in (t1b_path, t1w_path, t2_path, t2e_path):
        L._check_onnx_no_uint8_init(p)

    return {"tier1_board": t1b_mod, "tier1_world_head": t1w_mod, "tier2": t2_mod, "tier2_energy": t2e_mod}


# =============================================================================
# 7. Binary Chunk Formats (`MLG1` / `MLG2` / `MLBD`) & `game_id`-Disjoint Holdout
# =============================================================================
MLG1_MAGIC = b"MLG1"
MLG2_MAGIC = b"MLG2"
MLBD_MAGIC = b"MLBD"
MLGC_MAGIC = b"MLGC"
GEN_BIN_VERSION = 1
MLGC_VERSION = 1
MLGC_REC_BYTES = (MAX_TECHLINE * TECH_SLOT_DIM + GEN_SCAL_DIM) * 2  # 1344 + 56 = 1400 B

MLG1_DTYPE = np.dtype(
    [
        ("game_id", "<u8"),
        ("turn", "<u2"),
        ("num_boards", "u1"),
        ("abs_depth", "u1"),
        ("hand_is_sample", "u1"),
        ("pad", "u1", (3,)),
        ("visits", "<u4"),
        ("search_q", "<f4"),
        ("outcome", "<f4"),
        ("t1_world_v", "<f4"),
        ("tech_slots", "<f4", (MAX_TECHLINE, TECH_SLOT_DIM)),
        ("gen_scal", "<f4", (GEN_SCAL_DIM,)),
        ("board_mask", "<f4", (B_MAX,)),
        ("pool_h128", "<f4", (B_MAX, 256)),
        ("hand_b", "u1", (B_MAX, L.SPELL_CHANNELS, L.NUM_SPELLS)),
    ]
)
assert MLG1_DTYPE.itemsize % 4 == 0

MLG2_DTYPE = np.dtype(
    [
        ("game_id", "<u8"),
        ("root_id", "<u4"),
        ("visits", "<u4"),
        ("multi_ply_q", "<f4"),
        ("cand_delta", "<f4", (CAND_DELTA_DIM,)),
    ]
)
assert MLG2_DTYPE.itemsize % 4 == 0

MLBD_DTYPE = np.dtype(
    [
        ("game_id", "<u8"),
        ("turn", "<u2"),
        ("regime_c", "u1"),
        ("is_pos", "u1"),
        ("visits", "<u4"),
        ("m_b_adj", "<u2"),
        ("inc_me", "<u2"),
        ("reb_opp", "<u2"),
        ("m_eff_rem", "<u2"),
        ("q_sink", "<f4"),
        ("pool_h128", "<f4", (256,)),
        ("hand_b", "u1", (L.SPELL_CHANNELS, L.NUM_SPELLS)),
        ("tech_ctx", "<f4", (D_EMB,)),
        ("next_pool_h128", "<f4", (256,)),
        ("next_hand_b", "u1", (L.SPELL_CHANNELS, L.NUM_SPELLS)),
    ]
)
assert MLBD_DTYPE.itemsize % 4 == 0

MLGC_DTYPE = np.dtype(
    [
        ("tech_slots", "<f2", (MAX_TECHLINE, TECH_SLOT_DIM)),
        ("gen_scal", "<f2", (GEN_SCAL_DIM,)),
    ]
)
assert MLGC_DTYPE.itemsize == MLGC_REC_BYTES == 1400


def write_gctx_chunk(path, recs, version=MLGC_VERSION):
    """Write a 1:1 `MLGC` v1 sidecar (`<stem>.gctx`, 16B header + `n_rec * 1400` B)."""
    arr = np.ascontiguousarray(recs, dtype=MLGC_DTYPE)
    write_gen_chunk(path, MLGC_MAGIC, arr, version=version)


class GctxSidecar:
    """1:1 `MLGC` v1 sidecar holding raw `(tech_slots: f16[N, 24, 28], gen_scal: f16[N, 28])`
    on CPU so `TechlineEncoder` is recomputed live per minibatch (zero latent drift across
    `WINDOW=12` generations, negligible GPU VRAM)."""

    def __init__(self, arr):
        arr_c = np.ascontiguousarray(arr, dtype=MLGC_DTYPE)
        self.tech_slots = torch.from_numpy(np.ascontiguousarray(arr_c["tech_slots"]))
        self.gen_scal = torch.from_numpy(np.ascontiguousarray(arr_c["gen_scal"]))
        assert self.tech_slots.ndim == 3 and self.tech_slots.shape[1:] == (MAX_TECHLINE, TECH_SLOT_DIM)
        assert self.gen_scal.ndim == 2 and self.gen_scal.shape[1] == GEN_SCAL_DIM

    def __len__(self):
        return int(self.tech_slots.shape[0])

    def subset(self, mask_or_idx):
        if isinstance(mask_or_idx, np.ndarray):
            idx = torch.from_numpy(mask_or_idx)
        elif torch.is_tensor(mask_or_idx):
            idx = mask_or_idx.detach().to("cpu")
        else:
            idx = torch.as_tensor(mask_or_idx, device="cpu")
        out = GctxSidecar.__new__(GctxSidecar)
        out.tech_slots = self.tech_slots[idx]
        out.gen_scal = self.gen_scal[idx]
        return out

    def live_techline_ctx(self, techline_enc, idx, dev, dtype=torch.float32, grad_scale=0.0):
        idx_cpu = idx.detach().to("cpu") if torch.is_tensor(idx) else torch.as_tensor(idx, dtype=torch.long)
        ts = self.tech_slots[idx_cpu].to(device=dev, dtype=torch.float32, non_blocking=True)
        gs = self.gen_scal[idx_cpu].to(device=dev, dtype=torch.float32, non_blocking=True)
        s = float(grad_scale)
        if s > 0.0 and torch.is_grad_enabled():
            tctx_live = techline_enc(ts, gs)
            if abs(s - 1.0) <= 1e-6:
                tctx = tctx_live
            else:
                tctx = tctx_live.detach() + (tctx_live - tctx_live.detach()) * s
        else:
            with torch.no_grad():
                tctx = techline_enc(ts, gs).detach()
        return tctx.to(dtype=dtype)


def read_gctx_for_chunks(dirs, subdir, expected_n=None):
    """Read sibling `<stem>.gctx` (`MLGC` v1) sidecars for `<dir>/<subdir>/chunk_*.bin` in exact
    loader order. Returns `None` cleanly when absent (100% `board10_spells` backward compatibility);
    raises `ValueError` on partial/mismatched sidecars and asserts exact `n_rec` alignment when present."""
    files = [
        p
        for d in dirs
        for sb in str(subdir).split(",")
        for p in sorted(glob.glob(os.path.join(d, sb, "chunk_*.bin")))
    ]
    if not files:
        return None
    nonempty = []
    for p in files:
        with open(p, "rb") as f:
            hdr = f.read(16)
        if len(hdr) < 16:
            raise ValueError(f"truncated chunk header in {p}")
        mg, _ver, cnt, _rec_b = struct.unpack("<4sIII", hdr)
        if cnt > 0:
            nonempty.append((p, mg, int(cnt)))
    if not nonempty:
        return None
    gctx_paths = [(p, mg, cnt, p[:-4] + ".gctx") for p, mg, cnt in nonempty]
    present = [os.path.exists(gp) for _, _, _, gp in gctx_paths]
    if not any(present):
        return None
    if not all(present):
        missing = [gp for (_, _, _, gp), ok in zip(gctx_paths, present) if not ok]
        raise ValueError(
            f"partial .gctx sidecars in {subdir}: {sum(present)}/{len(present)} present; missing e.g. {missing[:3]}"
        )
    chunks = []
    for p, mg, cnt, gp in gctx_paths:
        arr = _read_single_gen_chunk(gp, MLGC_MAGIC, MLGC_DTYPE)
        if mg in (L.MSTA_MAGIC, L.MLA2_MAGIC) and len(arr) != cnt:
            raise ValueError(f"{gp}: n_rec={len(arr)} != {p} count={cnt}")
        chunks.append(arr)
    full = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=MLGC_DTYPE)
    if expected_n is not None and len(full) != int(expected_n):
        raise ValueError(f"gctx total n_rec={len(full)} != expected_n={int(expected_n)} for subdir={subdir}")
    return GctxSidecar(full)


def _resolve_tctx(gctx, techline_enc, idx, dev, dtype, grad_scale=0.0):
    if gctx is not None and techline_enc is not None:
        return gctx.live_techline_ctx(techline_enc, idx, dev, dtype=dtype, grad_scale=grad_scale)
    return torch.zeros(len(idx), D_EMB, device=dev, dtype=dtype)


def mlg1_outcome_value_discounted(r_g1, max_turns=L.MAX_TURNS, depth_lambda=L.DEPTH_LAMBDA):
    """Compute depth-discounted `MLG1` outcome targets matching Rust `StepState::terminal_value`
    and `L.outcome_value_discounted` (`DEPTH_LAMBDA=0.5`, `MAX_TURNS=30`).

    Uses each game's final recorded `turns_left` from `gen_scal[:, 9]` (`turns_left / 30.0`)
    grouped by `game_id`:
      - `min_tl_int >= max_turns` (game ended >= 30 turns before turn_cap): `rem = max_turns` -> exact `1.0 / 0.5 / 0.0`.
      - `min_tl_int <= 1` (turn-cap adjudication after `turn = cap - 1`): `rem = 0` -> `0.75 / 0.5 / 0.25`.
      - `2 <= min_tl_int < max_turns`: `rem = min_tl_int`, `eff_end = max_turns - rem`,
        `margin = 0.5 * (1 - depth_lambda * eff_end / max_turns)`.
    Unknown / explore-masked rows (`outcome < 0` or non-finite) remain `-1.0`.
    """
    n = len(r_g1)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    mt = int(max_turns)
    oc = r_g1["outcome"].astype(np.float32)
    known = np.isfinite(oc) & (oc >= np.float32(0.0))
    if not bool(known.any()):
        return np.full(n, -1.0, dtype=np.float32)

    tl_frac = np.clip(np.nan_to_num(r_g1["gen_scal"][:, 9].astype(np.float32), nan=1.0), 0.0, 1.0)
    tl_int = np.rint(tl_frac * float(mt)).astype(np.int32)
    gids = r_g1["game_id"]
    u_gids, inv = np.unique(gids, return_inverse=True)
    g_min_tl = np.full(len(u_gids), mt, dtype=np.int32)
    np.minimum.at(g_min_tl, inv, tl_int)
    min_tl_row = g_min_tl[inv]
    rem = np.where(min_tl_row <= 1, np.int32(0), np.minimum(min_tl_row, np.int32(mt)))
    eff_end = np.maximum(np.int32(mt) - rem, np.int32(0)).astype(np.float32)
    margin = np.float32(0.5) * (np.float32(1.0) - np.float32(depth_lambda) * eff_end / np.float32(mt))
    sign = np.float32(2.0) * np.clip(oc, 0.0, 1.0) - np.float32(1.0)
    z_d = np.where(known, np.float32(0.5) + margin * sign, np.float32(-1.0)).astype(np.float32)
    return z_d


def write_gen_chunk(path, magic, recs, version=GEN_BIN_VERSION):
    """Write a versioned 16B-header binary chunk (`MLG1`, `MLG2`, or `MLBD`)."""
    arr = np.ascontiguousarray(recs)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIII", magic, int(version), int(len(arr)), int(arr.dtype.itemsize)))
        if len(arr):
            f.write(arr.tobytes())


def _read_single_gen_chunk(path, magic, dtype):
    with open(path, "rb") as f:
        hdr = f.read(16)
        if len(hdr) < 16:
            raise ValueError(f"truncated header in {path}")
        mg, ver, cnt, rec_b = struct.unpack("<4sIII", hdr)
        if mg != magic:
            raise ValueError(f"{path}: expected magic {magic!r}, got {mg!r}")
        if ver != GEN_BIN_VERSION or rec_b != dtype.itemsize:
            raise ValueError(f"{path}: incompatible version={ver} rec_bytes={rec_b} (expected {GEN_BIN_VERSION}/{dtype.itemsize})")
        if cnt <= 0:
            return np.zeros(0, dtype=dtype)
        buf = np.fromfile(f, dtype=dtype, count=cnt)
        if len(buf) != cnt:
            raise ValueError(f"{path}: expected {cnt} records, got {len(buf)}")
        return buf


def read_gen_chunks(dirs, subdir, magic, dtype):
    """Load all `<dir>/<subdir>/chunk_*.bin` records matching `(magic, dtype.itemsize)`."""
    files = [p for d in dirs for p in sorted(glob.glob(os.path.join(d, subdir, "chunk_*.bin")))]
    if not files:
        return np.zeros(0, dtype=dtype), 0
    chunks = []
    for p in files:
        arr = _read_single_gen_chunk(p, magic, dtype)
        if len(arr):
            chunks.append(arr)
    if not chunks:
        return np.zeros(0, dtype=dtype), len(files)
    return np.concatenate(chunks, axis=0), len(files)


def read_gen_t1_t2_paired(data_dirs):
    """Load `gen_t1/chunk_*.bin` (`MLG1`) and `gen_t2/chunk_*.bin` (`MLG2`) with exact multi-chunk
    root joining (`#131.2`) without changing `MLG1_DTYPE` / `MLG2_DTYPE` byte layouts.

    Supports chunk-local `root_id` (`0..len(chunk_g1)`), per-game `root_id` (`0..K`), and global
    `root_id`, and asserts `r_g1[r_idx]["game_id"] == r_g2[i]["game_id"]` on every joined group.
    Returns `(r_g1, n_f1, r_g2, n_f2, g2_groups)` where `g2_groups` is a list of `(r_idx, idx_g2_np)`.
    """
    g1_chunks = []
    g2_chunks = []
    g2_ridx_chunks = []
    n_f1 = 0
    n_f2 = 0
    cum_g1 = 0
    unpaired_g2_files = []

    for d in data_dirs:
        g1_files = sorted(glob.glob(os.path.join(d, "gen_t1", "chunk_*.bin")))
        g2_files = sorted(glob.glob(os.path.join(d, "gen_t2", "chunk_*.bin")))
        g2_by_base = {os.path.basename(p): p for p in g2_files}
        seen_g2 = set()

        for p1 in g1_files:
            n_f1 += 1
            arr1 = _read_single_gen_chunk(p1, MLG1_MAGIC, MLG1_DTYPE)
            n1 = len(arr1)
            base1 = cum_g1
            if n1:
                g1_chunks.append(arr1)
                cum_g1 += n1

            bn = os.path.basename(p1)
            if bn in g2_by_base:
                p2 = g2_by_base[bn]
                seen_g2.add(bn)
                n_f2 += 1
                arr2 = _read_single_gen_chunk(p2, MLG2_MAGIC, MLG2_DTYPE)
                if len(arr2):
                    g2_chunks.append(arr2)
                    # Vectorized fast path for chunk-local `0 <= root_id < n1` matching `game_id`.
                    g2_rids = arr2["root_id"].astype(np.int64)
                    g2_gids = arr2["game_id"]
                    in_b = (g2_rids >= 0) & (g2_rids < n1)
                    ok_local = np.zeros(len(arr2), dtype=bool)
                    if n1 > 0 and bool(in_b.any()):
                        ok_local[in_b] = arr1["game_id"][g2_rids[in_b]] == g2_gids[in_b]
                    ridx_arr = np.where(ok_local, base1 + g2_rids, np.int64(-1))
                    if n1 > 0 and not bool(ok_local.all()):
                        chunk_gid_rows = {}
                        g1_gids = arr1["game_id"]
                        for loc_i in range(n1):
                            chunk_gid_rows.setdefault(int(g1_gids[loc_i]), []).append(base1 + loc_i)
                        for j in np.flatnonzero(~ok_local):
                            c_rows = chunk_gid_rows.get(int(g2_gids[j]))
                            rid = int(g2_rids[j])
                            if c_rows is not None and 0 <= rid < len(c_rows):
                                ridx_arr[j] = c_rows[rid]
                    g2_ridx_chunks.append(ridx_arr)

        for bn, p2 in sorted(g2_by_base.items()):
            if bn not in seen_g2:
                unpaired_g2_files.append(p2)

    for p2 in unpaired_g2_files:
        n_f2 += 1
        arr2 = _read_single_gen_chunk(p2, MLG2_MAGIC, MLG2_DTYPE)
        if len(arr2):
            g2_chunks.append(arr2)
            g2_ridx_chunks.append(np.full(len(arr2), -1, dtype=np.int64))

    r_g1 = np.concatenate(g1_chunks, axis=0) if g1_chunks else np.zeros(0, dtype=MLG1_DTYPE)
    r_g2 = np.concatenate(g2_chunks, axis=0) if g2_chunks else np.zeros(0, dtype=MLG2_DTYPE)
    g2_ridx = np.concatenate(g2_ridx_chunks, axis=0) if g2_ridx_chunks else np.zeros(0, dtype=np.int64)

    # Resolve any deferred / unpaired MLG2 rows against global `game_id -> rows` map (built lazily only if needed).
    if len(r_g1) and len(r_g2):
        unresolved = np.flatnonzero(g2_ridx < 0)
        if len(unresolved):
            global_gid_rows = {}
            g1_gids_all = r_g1["game_id"]
            for g_row in range(len(r_g1)):
                global_gid_rows.setdefault(int(g1_gids_all[g_row]), []).append(g_row)
            for j in unresolved:
                gid = int(r_g2["game_id"][j])
                rid = int(r_g2["root_id"][j])
                if 0 <= rid < len(r_g1) and int(r_g1["game_id"][rid]) == gid:
                    g2_ridx[j] = rid
                else:
                    g_rows = global_gid_rows.get(gid)
                    if g_rows is not None and 0 <= rid < len(g_rows):
                        g2_ridx[j] = g_rows[rid]

    g2_groups = []
    if len(r_g1) and len(r_g2):
        valid = np.flatnonzero(g2_ridx >= 0)
        if len(valid):
            # Group strictly by resolved global r_idx so siblings from different chunks NEVER merge!
            ord_v = valid[np.argsort(g2_ridx[valid], kind="stable")]
            r_sorted = g2_ridx[ord_v]
            # Vectorized integrity check across ALL resolved MLG2 rows at once (exact equivalence).
            g2_gids_ord = r_g2["game_id"][ord_v]
            g1_gids_ord = r_g1["game_id"][r_sorted]
            if not bool(np.all(g2_gids_ord == g1_gids_ord)):
                bad = int(np.flatnonzero(g2_gids_ord != g1_gids_ord)[0])
                r_idx_bad = int(r_sorted[bad])
                raise AssertionError(
                    f"MLG1/MLG2 game_id mismatch for r_idx={r_idx_bad}: expected {int(g1_gids_ord[bad])}, "
                    f"got {int(g2_gids_ord[bad])}"
                )
            splits = np.flatnonzero(np.diff(r_sorted) != 0) + 1
            starts = np.concatenate([[0], splits])
            ends = np.concatenate([splits, [len(ord_v)]])
            lens = ends - starts
            r_first = r_sorted[starts]
            slices = np.split(ord_v, splits)
            g2_groups = [
                (int(r_i), sl)
                for r_i, ln, sl in zip(r_first.tolist(), lens.tolist(), slices)
                if ln >= 2
            ]

    return r_g1, n_f1, r_g2, n_f2, g2_groups


def game_id_holdout_mask(game_ids, holdout_every=20):
    """100% game-disjoint deterministic holdout mask from `game_id: u64` via splitmix64 mix."""
    g = np.asarray(game_ids, dtype=np.uint64)
    if holdout_every <= 1:
        return np.ones(len(g), dtype=bool)
    # Vectorized splitmix64 finalizer (avoids sequential game_id correlation)
    z = (g + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = z ^ (z >> np.uint64(31))
    return (z % np.uint64(int(holdout_every))) == np.uint64(0)


def run_generaling_train(
    gen_bundle,
    data_dirs,
    out_dir,
    dev="cpu",
    epochs=2.0,
    batch=128,
    lr=3e-4,
    wd=1e-4,
    holdout_every=20,
    energy_var_l2=5e-3,
    wf_min_visits=4,
    t1_min_visits=16,
    vicreg_w=0.1,
    seed=0,
    export_onnx=True,
    fp16_io=True,
):
    """Train Engine 1 (`GenCore`) and Engine 2 (`BoardEbm`) on `MLG1`/`MLG2`/`MLBD` chunks
    with strict `game_id: u64`-disjoint holdout and export `gen_core.onnx` + `board_ebm.onnx`."""
    assert_no_batchnorm(gen_bundle, "GeneralingBundle")
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    gen_bundle = gen_bundle.to(dev)

    r_g1, n_f1, r_g2, n_f2, g2_groups_all = read_gen_t1_t2_paired(data_dirs)
    r_bd, n_fb = read_gen_chunks(data_dirs, "board_ebm", MLBD_MAGIC, MLBD_DTYPE)

    ho1 = game_id_holdout_mask(r_g1["game_id"], holdout_every) if len(r_g1) else np.zeros(0, dtype=bool)
    tr1_idx = np.flatnonzero((~ho1) & (r_g1["visits"] >= int(t1_min_visits))) if len(r_g1) else np.zeros(0, dtype=np.int64)
    ho1_idx = np.flatnonzero(ho1 & (r_g1["visits"] >= int(t1_min_visits))) if len(r_g1) else np.zeros(0, dtype=np.int64)

    g2_groups_tr, g2_groups_ho = [], []
    if g2_groups_all:
        ho2 = game_id_holdout_mask(r_g2["game_id"], holdout_every)
        for r_idx, idx_g in g2_groups_all:
            if bool(ho2[idx_g[0]]):
                g2_groups_ho.append((r_idx, idx_g))
            else:
                g2_groups_tr.append((r_idx, idx_g))

    ho_bd = game_id_holdout_mask(r_bd["game_id"], holdout_every) if len(r_bd) else np.zeros(0, dtype=bool)
    tr_bd_idx = np.flatnonzero(~ho_bd) if len(r_bd) else np.zeros(0, dtype=np.int64)
    ho_bd_idx = np.flatnonzero(ho_bd) if len(r_bd) else np.zeros(0, dtype=np.int64)

    named_ps = [(f"gen.{n}", p) for n, p in gen_bundle.named_parameters()]
    groups, _, _, _ = L._build_opt_groups([("main", named_ps, lr)], wd, True)
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=wd)

    n_base = max(len(tr1_idx), len(g2_groups_tr), len(tr_bd_idx), 1)
    steps = max(1, int(round(float(epochs) * n_base / max(int(batch), 1))))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    gen_bundle.train()
    metrics = {
        "mlg1_files": n_f1, "mlg1_total": len(r_g1), "mlg1_train": len(tr1_idx), "mlg1_holdout": len(ho1_idx),
        "mlg2_files": n_f2, "mlg2_groups_train": len(g2_groups_tr), "mlg2_groups_holdout": len(g2_groups_ho),
        "mlbd_files": n_fb, "mlbd_train": len(tr_bd_idx), "mlbd_holdout": len(ho_bd_idx),
        "steps": steps,
    }

    last_losses = {}
    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        tot_loss = None

        # 1. Engine 1: GenT1 + BoardSummarizer VICReg
        if len(tr1_idx) > 0:
            sel = rng.choice(tr1_idx, size=min(int(batch), len(tr1_idx)), replace=len(tr1_idx) < int(batch))
            sub = r_g1[sel]
            ts = torch.from_numpy(np.ascontiguousarray(sub["tech_slots"])).to(dev)
            gs = torch.from_numpy(np.ascontiguousarray(sub["gen_scal"])).to(dev)
            bm = torch.from_numpy(np.ascontiguousarray(sub["board_mask"])).to(dev)
            ph = torch.from_numpy(np.ascontiguousarray(sub["pool_h128"])).to(dev)
            hb = torch.from_numpy(np.ascontiguousarray(sub["hand_b"])).to(dev)
            sq = torch.from_numpy(np.ascontiguousarray(sub["search_q"])).to(dev)
            oc = torch.from_numpy(np.ascontiguousarray(sub["outcome"])).to(dev)
            tw = torch.from_numpy(np.ascontiguousarray(sub["t1_world_v"])).to(dev)

            tctx = gen_bundle.techline_enc(ts, gs)
            zb = gen_bundle.board_sum(ph.reshape(-1, 256), hb.reshape(-1, L.SPELL_CHANNELS, L.NUM_SPELLS)).reshape(-1, B_MAX, D_EMB)
            zu = gen_bundle.board_agg(zb, bm)
            _, v_g1 = gen_bundle.gen_t1(tctx, zu, gs)

            l_g1 = (v_g1 - sq).pow(2).mean()
            if bool((tw >= 0.0).any()):
                m_tw = tw >= 0.0
                l_g1 = l_g1 + 0.5 * (v_g1[m_tw] - tw[m_tw]).pow(2).mean()
            if bool((oc >= 0.0).any()):
                m_oc = oc >= 0.0
                l_g1 = l_g1 + 0.25 * (v_g1[m_oc] - oc[m_oc]).pow(2).mean()
            act_zb = zb[bm > 0.5]
            l_vic = vicreg_loss(act_zb) if len(act_zb) >= 4 else (v_g1.sum() * 0.0)
            l1_tot = l_g1 + float(vicreg_w) * l_vic
            tot_loss = l1_tot if tot_loss is None else (tot_loss + l1_tot)
            last_losses["gen_t1"] = float(l_g1.detach())
            last_losses["vicreg"] = float(l_vic.detach())

        # 2. Engine 1: GenT2 shift-invariant energy + v_g2
        if len(g2_groups_tr) > 0:
            ng_b = min(max(int(batch) // 4, 4), len(g2_groups_tr))
            g_sel = rng.choice(len(g2_groups_tr), size=ng_b, replace=False)
            root_ids = [g2_groups_tr[int(i)][0] for i in g_sel]
            sub_r = r_g1[root_ids]
            ts_r = torch.from_numpy(np.ascontiguousarray(sub_r["tech_slots"])).to(dev)
            gs_r = torch.from_numpy(np.ascontiguousarray(sub_r["gen_scal"])).to(dev)
            bm_r = torch.from_numpy(np.ascontiguousarray(sub_r["board_mask"])).to(dev)
            ph_r = torch.from_numpy(np.ascontiguousarray(sub_r["pool_h128"])).to(dev)
            hb_r = torch.from_numpy(np.ascontiguousarray(sub_r["hand_b"])).to(dev)

            tctx_r = gen_bundle.techline_enc(ts_r, gs_r)
            zb_r = gen_bundle.board_sum(ph_r.reshape(-1, 256), hb_r.reshape(-1, L.SPELL_CHANNELS, L.NUM_SPELLS)).reshape(-1, B_MAX, D_EMB)
            zu_r = gen_bundle.board_agg(zb_r, bm_r)
            gh_r, _ = gen_bundle.gen_t1(tctx_r, zu_r, gs_r)

            cd_l, grp_l, q_l, v_l = [], [], [], []
            for loc_g, gi in enumerate(g_sel):
                c_idx = g2_groups_tr[int(gi)][1]
                sub_c = r_g2[c_idx]
                cd_l.append(sub_c["cand_delta"])
                grp_l.append(np.full(len(c_idx), loc_g, dtype=np.int64))
                q_l.append(sub_c["multi_ply_q"])
                v_l.append(sub_c["visits"])
            cd_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(cd_l, axis=0))).to(dev)
            grp_t = torch.from_numpy(np.concatenate(grp_l, axis=0)).to(dev)
            q_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(q_l, axis=0))).to(dev)
            v_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(v_l, axis=0))).to(dev)

            eg, vg2 = gen_bundle.gen_t2(gh_r, grp_t, cd_t)
            l_e = gen_energy_loss(eg, grp_t, q_t, v_t, var_l2=energy_var_l2, wf_min_visits=wf_min_visits)
            l_v2 = (vg2 - q_t).pow(2).mean()
            l2_tot = l_e + l_v2
            tot_loss = l2_tot if tot_loss is None else (tot_loss + l2_tot)
            last_losses["gen_t2_energy"] = float(l_e.detach())
            last_losses["gen_t2_v"] = float(l_v2.detach())
            last_losses["gen_e_sd"] = gen_energy_sd(eg, grp_t, q_t)

        # 3. Engine 2: CurriedBoardEbm + BoardProposalNet
        if len(tr_bd_idx) > 0:
            sel_b = rng.choice(tr_bd_idx, size=min(int(batch), len(tr_bd_idx)), replace=len(tr_bd_idx) < int(batch))
            sub_b = r_bd[sel_b]
            ph_b = torch.from_numpy(np.ascontiguousarray(sub_b["pool_h128"])).to(dev)
            hb_b = torch.from_numpy(np.ascontiguousarray(sub_b["hand_b"])).to(dev)
            tc_b = torch.from_numpy(np.ascontiguousarray(sub_b["tech_ctx"])).to(dev)
            nph_b = torch.from_numpy(np.ascontiguousarray(sub_b["next_pool_h128"])).to(dev)
            nhb_b = torch.from_numpy(np.ascontiguousarray(sub_b["next_hand_b"])).to(dev)

            reg_c = torch.from_numpy(sub_b["regime_c"].astype(np.int64)).to(dev)
            is_pos = torch.from_numpy(sub_b["is_pos"].astype(np.float32)).to(dev)
            vis_b = torch.from_numpy(sub_b["visits"].astype(np.float32)).to(dev)
            m_adj = torch.from_numpy(sub_b["m_b_adj"].astype(np.int64)).to(dev)
            inc_b = torch.from_numpy(sub_b["inc_me"].astype(np.int64)).to(dev)
            reb_b = torch.from_numpy(sub_b["reb_opp"].astype(np.int64)).to(dev)
            m_rem = torch.from_numpy(sub_b["m_eff_rem"].astype(np.float32)).to(dev).unsqueeze(-1)

            zb_e = gen_bundle.board_sum(ph_b, hb_b)
            with torch.no_grad():
                zb_next_tgt = gen_bundle.board_sum(nph_b, nhb_b)
            e_vec = torch.stack([m_adj.float() * 0.1, inc_b.float() * 0.1, reb_b.float() * 0.1], dim=-1)
            c_oh = F.one_hot(reg_c.clamp(0, NUM_REGIMES - 1), num_classes=NUM_REGIMES).float()

            lf, z_next_p = gen_bundle.board_ebm(zb_e.detach(), tc_b, e_vec, c_oh)
            l_cdf = pareto_cdf_loss(lf, is_pos, vis_b)
            l_zn = z_next_loss(z_next_p, zb_next_tgt, mask=is_pos) if bool((is_pos > 0.5).any()) else (lf.sum() * 0.0)

            pos_m = is_pos > 0.5
            if bool(pos_m.any()):
                lc, lm, li, lr_ = gen_bundle.board_prop(zb_e.detach()[pos_m], tc_b[pos_m], m_rem[pos_m])
                l_prop = proposal_fkl_loss(lc, lm, li, lr_, reg_c[pos_m], m_adj[pos_m], inc_b[pos_m], reb_b[pos_m], weights=vis_b[pos_m])
            else:
                l_prop = lf.sum() * 0.0
            l_ebm = l_cdf + l_zn + l_prop
            tot_loss = l_ebm if tot_loss is None else (tot_loss + l_ebm)
            last_losses["ebm_cdf"] = float(l_cdf.detach())
            last_losses["ebm_znext"] = float(l_zn.detach())
            last_losses["prop_fkl"] = float(l_prop.detach())

        if tot_loss is not None:
            tot_loss.backward()
            torch.nn.utils.clip_grad_norm_(gen_bundle.parameters(), 1.0)
            opt.step()
        sched.step()

    gen_bundle.eval()
    os.makedirs(out_dir, exist_ok=True)
    torch.save(gen_bundle.state_dict(), os.path.join(out_dir, "gen.pt"))
    if export_onnx:
        export_gen_core_onnx(gen_bundle, os.path.join(out_dir, "gen_core.onnx"), dev="cpu", fp16_io=fp16_io)
        export_board_ebm_onnx(gen_bundle, os.path.join(out_dir, "board_ebm.onnx"), dev="cpu", fp16_io=fp16_io)
    metrics["last_losses"] = last_losses
    return metrics


# =============================================================================
# 8. Phase-0 Split-Global Offline Distillation (`--t1-split-global --distill-teacher`)
# =============================================================================
def _spearman_np(a, b):
    n = len(a)
    if n < 2:
        return 1.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    da = ra - ra.mean()
    db = rb - rb.mean()
    den = math.sqrt(float((da * da).sum() * (db * db).sum()))
    return 1.0 if den < 1e-12 else float((da * db).sum() / den)


@torch.no_grad()
def evaluate_split_global_vs_teacher(
    t0_t, trunk_t, t2_t,
    t0_s, trunk_s, t2_s, post_film,
    holdout_dir, dev, t1_node=True,
    max_t1=0, max_t2=0, max_e=512, batch_size=256, seed=20261220,
):
    """Evaluate Split-Global student `(t0_s, trunk_s, t2_s, post_film)` vs frozen teacher `(t0_t, trunk_t, t2_t)`
    on `fixed_holdout/{t1,t2,t1e}` (strictly read-only; runs fast on GPU or CPU!)."""
    for mod in (t0_t, trunk_t, t2_t, t0_s, trunk_s, t2_s, post_film):
        mod.eval()
    pos_value = not bool(t1_node)
    ns = int(t2_s.n_scalars)
    ls = int(t2_s.lv_slots)
    d_unit = int(t2_s.d_unit)
    adapter = SplitGlobalT2Adapter(t2_s).eval()

    rng = np.random.default_rng(int(seed))
    bank = L.RosterBank(d_unit=d_unit)
    recs_t1, rids_t1, _ = L.load_t1_arb([holdout_dir], bank, n_scalars=ns)
    recs_t2, kids_t2, rids_t2 = L.load_t2_arb([holdout_dir], bank, sub="t2", n_scalars=ns)
    es, _, _ = L.ArbESet.from_dirs([holdout_dir], bank, dev, n_scalars=ns)
    bank.to_device(dev)

    out = {"t1_node": bool(t1_node)}

    # --- 1. T1 ---
    if len(recs_t1) > 0:
        n_tot = len(recs_t1)
        n_use = n_tot if (max_t1 <= 0 or max_t1 >= n_tot) else int(max_t1)
        idx_t1 = np.sort(rng.choice(n_tot, size=n_use, replace=False)) if n_use < n_tot else np.arange(n_tot)
        t1_set = L.ArbT1Set(recs_t1[idx_t1], rids_t1[idx_t1], bank, dev)
        targets = torch.from_numpy(recs_t1["target"][idx_t1].astype(np.float32)).to(dev)
        t1_gctx_eval = read_gctx_for_chunks([holdout_dir], "t1", expected_n=len(recs_t1))
        t1_caps_eval = L.infer_t1_turn_cap(recs_t1, gctx=t1_gctx_eval)
        z_out, out_known = L.outcome_value_discounted(recs_t1[idx_t1], turn_cap=t1_caps_eval[idx_t1])
        z_out_t = torch.from_numpy(z_out).to(dev)
        out_known_t = torch.from_numpy(out_known).to(dev)
        has_search = torch.from_numpy(recs_t1["visits"][idx_t1] > 0).to(dev)

        v1_t_l, v1_s_l = [], []
        for a in range(0, n_use, batch_size):
            bi = torch.arange(a, min(a + batch_size, n_use), device=dev, dtype=torch.long)
            rb, rt, rsc, rr, rtbl, t0c_t, rnecro = t1_set.batch_inputs(t0_t, bi)
            rsp, rdur = t1_set.batch_spell_inputs(bi)
            h_t, bp_t, rs_t = trunk_t.forward_trunk_with_base(rb, rt, rsc, rr, rtbl, t0c_t, rnecro=rnecro, rdur=rdur)
            vn_t, vp_t = t2_t.forward_root_from_base(h_t, bp_t, rs_t, rsc, rr, t0c_t, rspell=rsp, rdur=rdur)
            v1_t = torch.sigmoid(vn_t if t1_node else vp_t)

            t0c_s, _, _, _ = bank.eval_t0(t0_s, t1_set.rids[bi])
            rsc_c = canonicalize_rscal_global(rsc, strip_money_from_nw=True)
            h_s, bp_s, rs_s = trunk_s.forward_trunk_with_base(rb, rt, rsc_c, rr, rtbl, t0c_s, rnecro=rnecro, rdur=rdur)
            gscal = extract_global_scal(rsc)
            z0 = torch.zeros(len(bi), D_EMB, device=dev, dtype=gscal.dtype)
            fgb = post_film(gscal, z0, z0)
            pidx = torch.arange(len(bi), device=dev, dtype=torch.int32)
            v1_s = adapter.forward_root(
                h_s, bp_s, rs_s, rsc_c, rr, t0c_s, pidx, rsp, gscal, fgb, rdur=rdur, pos_value=pos_value
            )
            v1_t_l.append(v1_t)
            v1_s_l.append(v1_s)

        v1_t_all = torch.cat(v1_t_l)
        v1_s_all = torch.cat(v1_s_l)
        dv1 = (v1_s_all - v1_t_all).abs().cpu().numpy()
        t1_r = {
            "n_records": int(n_use),
            "median_abs_dv1": float(np.median(dv1)),
            "mean_abs_dv1": float(np.mean(dv1)),
            "p90_abs_dv1": float(np.percentile(dv1, 90)),
            "max_abs_dv1": float(np.max(dv1)),
        }
        if bool(has_search.any()):
            t1_r["t1_mse_teacher"] = float((v1_t_all[has_search] - targets[has_search]).pow(2).mean())
            t1_r["t1_mse_student"] = float((v1_s_all[has_search] - targets[has_search]).pow(2).mean())
            t1_r["t1_mse_delta"] = t1_r["t1_mse_student"] - t1_r["t1_mse_teacher"]
        if bool(out_known_t.any()):
            t1_r["t1_outcome_mse_teacher"] = float((v1_t_all[out_known_t] - z_out_t[out_known_t]).pow(2).mean())
            t1_r["t1_outcome_mse_student"] = float((v1_s_all[out_known_t] - z_out_t[out_known_t]).pow(2).mean())
            t1_r["t1_outcome_mse_delta"] = t1_r["t1_outcome_mse_student"] - t1_r["t1_outcome_mse_teacher"]
        out["t1"] = t1_r

    # --- 2. T2 ---
    if len(recs_t2) > 0:
        t2_set = L.ArbT2Set(recs_t2, kids_t2, rids_t2, bank, dev, lv_slots=ls)
        valid_t2 = np.flatnonzero(recs_t2["kids"] >= 2)
        n_use = len(valid_t2) if (max_t2 <= 0 or max_t2 >= len(valid_t2)) else int(max_t2)
        idx_t2 = np.sort(rng.choice(valid_t2, size=n_use, replace=False)) if n_use < len(valid_t2) else valid_t2

        agree_cnt = 0
        agree_m05 = 0
        tot_m05 = 0
        agree_m10 = 0
        tot_m10 = 0
        tot_t2 = 0
        kl_sum = 0.0
        dv2_l = []
        for a in range(0, n_use, batch_size):
            bi = torch.from_numpy(idx_t2[a : min(a + batch_size, n_use)].astype(np.int64)).to(dev)
            t0c_t, t0s_t, rtbl, rnecro = bank.eval_t0(t0_t, t2_set.rids[bi])
            t0c_s, t0s_s, _, _ = bank.eval_t0(t0_s, t2_set.rids[bi])
            rb = t2_set.rboard[bi].to(torch.int32)
            rt = t2_set.rterr[bi].to(torch.int32)
            rr = t2_set.rreinf[bi].float()
            rsc = t2_set.rscal[bi]
            nf = t2_set.nfinal[bi].to(torch.int32)
            nfl = t2_set.nflags[bi].to(torch.int32)
            nr = t2_set.nreinf[bi].float()
            nsc = t2_set.nscal[bi]
            rdur = t2_set.rdur[bi]
            ndur = t2_set.ndur[bi]
            nsp = t2_set.nspell[bi]

            h_t, bp_t, _ = trunk_t.forward_trunk_with_base(rb, rt, rsc, rr, rtbl, t0c_t, rnecro=rnecro, rdur=rdur)
            lg_t, _, v2_t, _ = t2_t(
                h_t, rb, rt, rtbl, t0c_t, t0s_t, nf, nfl, nr, nsc,
                rnecro=rnecro, base_p=bp_t, need_ehead=False, rdur=rdur, ndur=ndur, nspell=nsp,
            )

            rsc_c = canonicalize_rscal_global(rsc, strip_money_from_nw=True)
            h_s, bp_s, _ = trunk_s.forward_trunk_with_base(rb, rt, rsc_c, rr, rtbl, t0c_s, rnecro=rnecro, rdur=rdur)
            gscal = extract_global_scal(rsc)
            z0 = torch.zeros(len(bi), D_EMB, device=dev, dtype=gscal.dtype)
            fgb = post_film(gscal, z0, z0)
            hidx = torch.arange(len(bi), device=dev, dtype=torch.int32)
            lg_s, _, v2_s, _ = adapter.forward_t2_dense(
                h_s, bp_s, t0c_s, t0s_s, rtbl, hidx, nf, nfl, nr, nsc, fgb,
                rnecro=rnecro, rdur=rdur, ndur=ndur, nspell=nsp, need_ehead=False,
            )

            dv2_l.append((torch.sigmoid(v2_s) - torch.sigmoid(v2_t)).abs().cpu().numpy())
            rec_of, kid_idx = t2_set.batch(bi)
            kflat = t2_set.kflat[kid_idx].long()
            stage_b = t2_set.stage_t[bi]
            g_cell = torch.where(L.is_joint_stage_tensor(stage_b[rec_of]), torch.zeros_like(rec_of), t2_set.kcell[kid_idx].long())
            grp_id = (rec_of * CELLS + g_cell).cpu().numpy()
            lt_k = lg_t[rec_of, kflat].cpu().numpy()
            ls_k = lg_s[rec_of, kflat].cpu().numpy()
            # Group kids by exact softmax group `(rec_of * CELLS + group_cell)` matching `losses_arb:9487-9490`
            ord_g = np.argsort(grp_id, kind="stable")
            g_s = grp_id[ord_g]
            lt_s = lt_k[ord_g]
            ls_s = ls_k[ord_g]
            splits = np.flatnonzero(np.diff(g_s)) + 1
            starts = np.concatenate([[0], splits])
            ends = np.concatenate([splits, [len(g_s)]])
            for s_, e_ in zip(starts, ends):
                if (e_ - s_) < 2:
                    continue
                a_t = lt_s[s_:e_]
                a_s = ls_s[s_:e_]
                eq_top1 = int(np.argmax(a_t)) == int(np.argmax(a_s))
                if eq_top1:
                    agree_cnt += 1
                a_t_m = a_t - np.max(a_t)
                a_s_m = a_s - np.max(a_s)
                lpt = a_t_m - np.log(np.sum(np.exp(a_t_m)))
                lps = a_s_m - np.log(np.sum(np.exp(a_s_m)))
                pt = np.exp(lpt)
                sp_desc = np.sort(pt)
                margin = float(sp_desc[-1] - sp_desc[-2])
                if margin >= 0.05:
                    tot_m05 += 1
                    if eq_top1:
                        agree_m05 += 1
                if margin >= 0.10:
                    tot_m10 += 1
                    if eq_top1:
                        agree_m10 += 1
                kl_sum += float(np.sum(pt * (lpt - lps)))
                tot_t2 += 1

        dv2_all = np.concatenate(dv2_l) if dv2_l else np.zeros(0, dtype=np.float32)
        out["t2"] = {
            "n_records": int(tot_t2),
            "top1_kid_agree": float(agree_cnt / max(tot_t2, 1)),
            "top1_kid_agree_m05": float(agree_m05 / max(tot_m05, 1)),
            "top1_kid_agree_m10": float(agree_m10 / max(tot_m10, 1)),
            "mean_prior_kl": float(kl_sum / max(tot_t2, 1)),
            "median_abs_dv2": float(np.median(dv2_all)) if len(dv2_all) else 0.0,
            "mean_abs_dv2": float(np.mean(dv2_all)) if len(dv2_all) else 0.0,
        }

    # --- 3. Energy ---
    if es.n > 0:
        nk_np = es.nkids_cpu.numpy()
        valid_eg = np.flatnonzero(nk_np >= 2)
        n_use = len(valid_eg) if (max_e <= 0 or max_e >= len(valid_eg)) else int(max_e)
        g_sel = np.sort(rng.choice(valid_eg, size=n_use, replace=False)) if n_use < len(valid_eg) else valid_eg

        top1_ag = 0
        sp_vals = []
        p_num, p_den = 0, 0
        et05_num, et05_den = 0, 0
        qr_t_num, qr_s_num = 0, 0
        et_all, es_all = [], []
        g_batch = 32
        for a in range(0, n_use, g_batch):
            gb_np = g_sel[a : min(a + g_batch, n_use)]
            g_cpu = torch.from_numpy(gb_np.astype(np.int64))
            rids_r, rboard_r, rterr_r, rreinf_r, rscal_r = es.root_rows_dev(g_cpu)
            _, rdur_r = es._gather_spell_rows_dev(es.root_cpu[g_cpu])
            t0c_t, _, rtbl_r, rnecro_r = bank.eval_t0(t0_t, rids_r)
            t0c_s, _, _, _ = bank.eval_t0(t0_s, rids_r)

            h_t, bp_t, _ = trunk_t.forward_trunk_with_base(rboard_r, rterr_r, rscal_r, rreinf_r, rtbl_r, t0c_t, rnecro=rnecro_r, rdur=rdur_r)
            rsc_c = canonicalize_rscal_global(rscal_r, strip_money_from_nw=True)
            h_s, bp_s, _ = trunk_s.forward_trunk_with_base(rboard_r, rterr_r, rsc_c, rreinf_r, rtbl_r, t0c_s, rnecro=rnecro_r, rdur=rdur_r)
            gscal_r = extract_global_scal(rscal_r)
            z0_r = torch.zeros(len(gb_np), D_EMB, device=dev, dtype=gscal_r.dtype)
            fgb_r = post_film(gscal_r, z0_r, z0_r)

            c_rows_l, grp_l, q_l = [], [], []
            for loc_g, gid in enumerate(gb_np):
                off_g = int(es.off_cpu[gid])
                nk_g = int(es.nkids_cpu[gid])
                c_idx = es.child_cpu[off_g : off_g + nk_g]
                c_rows_l.append(c_idx)
                grp_l.append(torch.full((nk_g,), loc_g, dtype=torch.long))
                q_l.append(es.q_cpu_np[c_idx.numpy()])
            c_rows = torch.cat(c_rows_l)
            grp_t = torch.cat(grp_l).to(dev)
            nf_c, nfl_c, nr_c, nsc_c = es._gather_rows_dev(c_rows, include_rids=False)
            nsp_c, ndur_c = es._gather_spell_rows_dev(c_rows)

            et = t2_t.forward_energy_factored(
                h_t, bp_t, t0c_t, rtbl_r, grp_t, nf_c, nfl_c, nsc_c, nr_c,
                rnecro_roots=rnecro_r, rdur_roots=rdur_r, nspell=nsp_c, ndur=ndur_c,
            ).cpu().numpy()
            es_ = adapter.forward_energy_factored(
                h_s, bp_s, t0c_s, rtbl_r, grp_t, nf_c, nfl_c, nsc_c, nr_c,
                fgb_r, rnecro_roots=rnecro_r, rdur_roots=rdur_r, nspell=nsp_c, ndur=ndur_c,
            ).cpu().numpy()

            off_l = 0
            for q_g in q_l:
                nk_g = len(q_g)
                et_g = et[off_l : off_l + nk_g]
                es_g = es_[off_l : off_l + nk_g]
                off_l += nk_g
                et_all.append(et_g - et_g.mean())
                es_all.append(es_g - es_g.mean())
                if int(np.argmax(et_g)) == int(np.argmax(es_g)):
                    top1_ag += 1
                sp_vals.append(_spearman_np(et_g, es_g))
                if nk_g <= 128:
                    de_t_mat = et_g[:, None] - et_g[None, :]
                    de_s_mat = es_g[:, None] - es_g[None, :]
                    dq = q_g[:, None] - q_g[None, :]
                    msk = dq > 0.02
                    if bool(msk.any()):
                        de_t = de_t_mat[msk]
                        de_s = de_s_mat[msk]
                        p_num += int(np.sum((de_t > 0) == (de_s > 0)))
                        p_den += int(msk.sum())
                        qr_t_num += int(np.sum(de_t > 0))
                        qr_s_num += int(np.sum(de_s > 0))
                    mt05 = de_t_mat > 0.5
                    if bool(mt05.any()):
                        et05_num += int(np.sum(de_s_mat[mt05] > 0))
                        et05_den += int(mt05.sum())

        et_cat = np.concatenate(et_all) if et_all else np.zeros(0)
        es_cat = np.concatenate(es_all) if es_all else np.zeros(0)
        out["energy"] = {
            "n_groups": int(n_use),
            "top1_energy_agree": float(top1_ag / max(n_use, 1)),
            "mean_spearman": float(np.mean(sp_vals)) if sp_vals else 1.0,
            "pair_order_agree": float(p_num / max(p_den, 1)),
            "e_cent_rmse": float(np.sqrt(np.mean((es_cat - et_cat) ** 2))) if len(et_cat) else 0.0,
            "e_agree_t05": float(et05_num / max(et05_den, 1)),
            "e_q_rank_acc_teacher": float(qr_t_num / max(p_den, 1)),
            "e_q_rank_acc_student": float(qr_s_num / max(p_den, 1)),
            "e_sd_teacher": float(np.std(et_cat)) if len(et_cat) else 0.0,
            "e_sd_student": float(np.std(es_cat)) if len(es_cat) else 0.0,
        }

    return out


def _energy_distill_loss(e_s, e_t, grp, n_groups, var_match_w=5e-3):
    """Strictly shift-invariant centered energy MSE + pairwise teacher-ranking + centered variance match.
    NEVER computes raw energy MSE (prevents DC-offset shock!)."""
    es = e_s.float()
    et = e_t.detach().float()
    cent_losses = []
    pair_losses = []
    var_losses = []
    for g in range(int(n_groups)):
        sel = grp == g
        if int(sel.sum()) < 2:
            continue
        es_g = es[sel]
        et_g = et[sel]
        es_c = es_g - es_g.mean()
        et_c = et_g - et_g.mean()
        cent_losses.append((es_c - et_c).pow(2).mean())
        de_t = et_g[:, None] - et_g[None, :]
        de_s = es_g[:, None] - es_g[None, :]
        valid = de_t > 0.05
        if bool(valid.any()):
            w = torch.where(valid, de_t.clamp(max=2.0), torch.zeros_like(de_t))
            pair_losses.append((w * F.softplus(-de_s)).sum() / w.sum().clamp_min(1e-6))
        var_losses.append((es_c.pow(2).mean() - et_c.pow(2).mean()).abs())
    zero = es.sum() * 0.0
    l_c = torch.stack(cent_losses).mean() if cent_losses else zero
    l_p = torch.stack(pair_losses).mean() if pair_losses else zero
    l_v = torch.stack(var_losses).mean() if var_losses else zero
    return l_c + l_p + float(var_match_w) * l_v


def _energy_cf_delta_loss(e_s_orig, e_s_cf, e_t_orig, e_t_cf, grp, n_groups):
    """Shift-invariant counterfactual energy-sensitivity delta loss: matches per-group centered
    `(e_cf - e_orig)` between student and frozen teacher across surviving affordable children."""
    eso = e_s_orig.float()
    esc = e_s_cf.float()
    eto = e_t_orig.detach().float()
    etc = e_t_cf.detach().float()
    losses = []
    for g in range(int(n_groups)):
        sel = grp == g
        if int(sel.sum()) < 2:
            continue
        de_s = (esc[sel] - esc[sel].mean()) - (eso[sel] - eso[sel].mean())
        de_t = (etc[sel] - etc[sel].mean()) - (eto[sel] - eto[sel].mean())
        losses.append((de_s - de_t).pow(2).mean())
    if not losses:
        return esc.sum() * 0.0
    return torch.stack(losses).mean()


def run_split_global_distill(
    t0_net,
    trunk,
    t2,
    gen_bundle,
    teacher_dir,
    data_dirs,
    out_dir,
    dev,
    args,
    amp_ctx,
    scaler,
    fixed_holdout_dir=None,
    trunk_lr_scale=0.1,
    t1_node=True,
):
    """Phase-0 offline distillation of Split-Global `(t0_net, trunk, t2, gen_bundle)` against frozen
    teacher (`teacher_dir`, e.g. `gens114`) with frozen BN stats (`bn_stats_crc` unchanged!)."""
    import upgrade_to_generaling as UG

    t0_start = time.time()
    assert_no_batchnorm(gen_bundle, "GeneralingBundle")
    bn_crc_before = L._bn_stats_crc(trunk.net, t2, t0_net, gen_bundle)

    # Load frozen teacher strictly read-only
    t0_t, net1_t, trunk_t, t2_t, _t_meta, _t_lat, _t_cfg = UG.load_spell_checkpoint(teacher_dir)
    t0_t = t0_t.to(dev).eval()
    trunk_t = trunk_t.to(dev).eval()
    t2_t = t2_t.to(dev).eval()
    for mod in (t0_t, trunk_t, t2_t):
        for p in mod.parameters():
            p.requires_grad_(False)

    t0_net = t0_net.to(dev)
    trunk = trunk.to(dev)
    t2 = t2.to(dev)
    gen_bundle = gen_bundle.to(dev)
    adapter = SplitGlobalT2Adapter(t2)
    pos_value = not bool(t1_node)
    ns = int(t2.n_scalars)
    ls = int(t2.lv_slots)
    d_unit = int(t2.d_unit)

    # Freeze ALL BatchNorm running stats unconditionally (`bn_stats_crc` invariant!)
    def _freeze_all_bn():
        for mod in (t0_net, trunk, t2):
            for m in mod.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    m.eval()

    # Load training data (T1, T2, T1E) into shared RosterBank
    bank = L.RosterBank(d_unit=d_unit)
    recs_t1, rids_t1, _ = L.load_t1_arb(data_dirs, bank, n_scalars=ns)
    recs_t2, kids_t2, rids_t2 = L.load_t2_arb(data_dirs, bank, sub="t2", n_scalars=ns)
    e_dirs = L.select_energy_dirs(data_dirs, args.energy_max_gens)[0] if args.energy_max_gens > 0 else data_dirs
    es, _, _ = L.ArbESet.from_dirs(e_dirs, bank, dev, n_scalars=ns)
    bank.to_device(dev)

    t1_set = L.ArbT1Set(recs_t1, rids_t1, bank, dev)
    t1_targets = torch.from_numpy(recs_t1["target"].astype(np.float32)).to(dev)
    t1_has_search = torch.from_numpy(recs_t1["visits"] > 0).to(dev)
    t1_gctx_p0 = read_gctx_for_chunks(data_dirs, "t1", expected_n=len(recs_t1)) if len(recs_t1) else None
    t1_caps_p0 = L.infer_t1_turn_cap(recs_t1, gctx=t1_gctx_p0)
    z_out_np, has_out_np = L.outcome_value_discounted(recs_t1, turn_cap=t1_caps_p0)
    t1_out = torch.from_numpy(z_out_np).to(dev)
    t1_has_out = torch.from_numpy(has_out_np).to(dev)
    t2_set = L.ArbT2Set(recs_t2, kids_t2, rids_t2, bank, dev, lv_slots=ls)
    valid_t2_idx = torch.from_numpy(np.flatnonzero(recs_t2["kids"] >= 2).astype(np.int64)).to(dev)
    valid_eg_cpu = np.flatnonzero(es.nkids_cpu.numpy() >= 2).astype(np.int64)

    print(
        f"Phase-0 split-global distill: data={len(data_dirs)} dirs "
        f"(t1={len(recs_t1)}, t2={len(valid_t2_idx)}/{len(recs_t2)}, t1e_groups={len(valid_eg_cpu)}), "
        f"trunk_lr_scale={trunk_lr_scale}, freeze_trunk={bool(args.freeze_trunk)}, bn_stats_crc={bn_crc_before}",
        flush=True,
    )

    ho_before = None
    if fixed_holdout_dir and not getattr(args, "skip_holdout_before", False):
        ho_before = evaluate_split_global_vs_teacher(
            t0_t, trunk_t, t2_t, t0_net, trunk, t2, gen_bundle.post_film,
            fixed_holdout_dir, dev, t1_node=t1_node, max_t1=2048, max_t2=2048, max_e=256,
        )
        print("phase0 fixed_holdout BEFORE:", json.dumps(ho_before), flush=True)

    # Build optimizer parameter groups
    eff_trunk_scale = 0.0 if args.freeze_trunk else float(trunk_lr_scale)
    lr = float(args.lr)
    wd = float(args.wd)
    param_sets = [
        ("film", [(f"gen.post_film.{n}", p) for n, p in gen_bundle.post_film.named_parameters()], lr * 3.0),
        ("t2", [(f"t2.{n}", p) for n, p in t2.named_parameters()], lr),
    ]
    if eff_trunk_scale > 0.0:
        trunk_named = (
            [(f"t0.{n}", p) for n, p in t0_net.named_parameters()]
            + [(f"net1.{n}", p) for n, p in trunk.net.named_parameters()]
        )
        param_sets.append(("trunk", trunk_named, lr * eff_trunk_scale))
    else:
        for mod in (t0_net, trunk):
            for p in mod.parameters():
                p.requires_grad_(False)

    opt_groups, _, _, clip_lists = L._build_opt_groups(param_sets, wd, bool(args.adam_no_decay_1d))
    opt = torch.optim.AdamW(opt_groups, lr=lr, weight_decay=wd)

    t2_batch_sz = int(args.batch)
    t1_batch_sz = int(args.t1_batch)
    e_batch_sz = min(int(args.energy_batch), 32)
    use_cf = bool(getattr(args, "distill_cf", False))
    cf_delta_w = float(getattr(args, "distill_cf_delta_weight", 1.0))
    cf_score_prob = float(getattr(args, "distill_cf_score_prob", 0.0))
    eval_every = int(getattr(args, "distill_eval_every", 0))
    distill_steps_override = int(getattr(args, "distill_steps", 0))
    if distill_steps_override > 0:
        steps = distill_steps_override
    else:
        steps = max(1, int(round(float(args.epochs) * len(valid_t2_idx) / max(t2_batch_sz, 1))))
    warmup = max(1, int(round((0.10 if use_cf else 0.05) * steps)))

    if use_cf:
        print(
            f"Phase-0 counterfactual (money, scores, turns) distillation ENABLED: "
            f"steps={steps}, warmup={warmup}, cf_delta_w={cf_delta_w}, "
            f"cf_score_prob={cf_score_prob}, eval_every={eval_every}",
            flush=True,
        )

    lr_min_frac = 0.10 if use_cf else 0.05

    def _lr_mult(step_i):
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / max(float(steps - warmup), 1.0)
        return lr_min_frac + (1.0 - lr_min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    swa_start_step = int(round(0.7 * steps)) if steps >= 20 else steps
    swa_state = None
    swa_count = 0
    trainable_mods = [("post_film", gen_bundle.post_film), ("t2", t2)]
    if eff_trunk_scale > 0.0:
        trainable_mods.extend([("t0", t0_net), ("net1", trunk.net)])

    rng_np = np.random.default_rng(int(args.seed) + 2026)
    g_t1 = torch.Generator(device=dev).manual_seed(int(args.seed) + 1)
    g_t2 = torch.Generator(device=dev).manual_seed(int(args.seed) + 2)
    g_cf = torch.Generator(device=dev).manual_seed(int(args.seed) + 3)

    log_every = max(1, steps // 10)
    for step in range(steps):
        t2.train()
        gen_bundle.post_film.train()
        if eff_trunk_scale > 0.0:
            t0_net.train()
            trunk.train()
        else:
            t0_net.eval()
            trunk.eval()
        _freeze_all_bn()

        opt.zero_grad(set_to_none=True)

        # --- Stream 1: T1 distillation ---
        bi1 = torch.randint(len(recs_t1), (min(t1_batch_sz, len(recs_t1)),), generator=g_t1, device=dev)
        rb1, rt1, rsc1, rr1, rtbl1, t0c1_t, rn1 = t1_set.batch_inputs(t0_t, bi1)
        rsp1, rdur1 = t1_set.batch_spell_inputs(bi1)
        if use_cf:
            rsc1_cf, _ = perturb_global_scalars_cf(
                rsc1, generator=g_cf, p_cf=1.0, p_score_perturb=cf_score_prob
            )
            with torch.no_grad(), amp_ctx():
                h1_t, bp1_t, rs1_t = trunk_t.forward_trunk_with_base(rb1, rt1, rsc1, rr1, rtbl1, t0c1_t, rnecro=rn1, rdur=rdur1)
                vn1_t, vp1_t = t2_t.forward_root_from_base(h1_t, bp1_t, rs1_t, rsc1, rr1, t0c1_t, rspell=rsp1, rdur=rdur1)
                v1_t_log = (vn1_t if t1_node else vp1_t).float()
                v1_t_p = torch.sigmoid(v1_t_log)
                h1_tc, bp1_tc, rs1_tc = trunk_t.forward_trunk_with_base(rb1, rt1, rsc1_cf, rr1, rtbl1, t0c1_t, rnecro=rn1, rdur=rdur1)
                vn1_tc, vp1_tc = t2_t.forward_root_from_base(h1_tc, bp1_tc, rs1_tc, rsc1_cf, rr1, t0c1_t, rspell=rsp1, rdur=rdur1)
                v1_tc_log = (vn1_tc if t1_node else vp1_tc).float()
                v1_tc_p = torch.sigmoid(v1_tc_log)

            with amp_ctx():
                t0c1_s, _, _, _ = bank.eval_t0(t0_net, t1_set.rids[bi1])
                rsc1_c = canonicalize_rscal_global(rsc1, strip_money_from_nw=True)
                h1_s, bp1_s, rs1_s = trunk.forward_trunk_with_base(rb1, rt1, rsc1_c, rr1, rtbl1, t0c1_s, rnecro=rn1, rdur=rdur1)
                nb1 = len(bi1)
                gscal1_both = torch.cat([extract_global_scal(rsc1), extract_global_scal(rsc1_cf)], dim=0)
                z0_1b = torch.zeros(2 * nb1, D_EMB, device=dev, dtype=gscal1_both.dtype)
                fgb1_both = gen_bundle.post_film(gscal1_both, z0_1b, z0_1b)
                pidx1_base = torch.arange(nb1, device=dev, dtype=torch.int32)
                pidx1_both = torch.cat([pidx1_base, pidx1_base], dim=0)
                rsp1_both = torch.cat([rsp1, rsp1], dim=0)
                v1_sb_log = adapter.forward_root_logits(
                    h1_s, bp1_s, rs1_s, rsc1_c, rr1, t0c1_s, pidx1_both, rsp1_both,
                    gscal1_both, fgb1_both, rdur=rdur1, pos_value=pos_value,
                ).float()
                v1_s_log, v1_sc_log = v1_sb_log[:nb1], v1_sb_log[nb1:]
                v1_s_p = torch.sigmoid(v1_s_log)
                v1_sc_p = torch.sigmoid(v1_sc_log)

            l_t1_o = 2.5 * (v1_s_p - v1_t_p).pow(2).mean() + 0.25 * (v1_s_log - v1_t_log).pow(2).mean()
            l_t1_c = 2.5 * (v1_sc_p - v1_tc_p).pow(2).mean() + 0.25 * (v1_sc_log - v1_tc_log).pow(2).mean()
            l_t1_d = (
                2.5 * ((v1_sc_p - v1_s_p) - (v1_tc_p - v1_t_p)).pow(2).mean()
                + 0.25 * ((v1_sc_log - v1_s_log) - (v1_tc_log - v1_t_log)).pow(2).mean()
            )
            l_t1 = 0.5 * (l_t1_o + l_t1_c) + cf_delta_w * l_t1_d
            # Real search/outcome calibration strictly on UNPERTURBED original rows only
            sr_m = t1_has_search[bi1]
            if bool(sr_m.any()):
                l_t1 = l_t1 + 0.10 * (v1_s_p[sr_m] - t1_targets[bi1][sr_m]).pow(2).mean()
            oc_m = t1_has_out[bi1]
            if bool(oc_m.any()):
                l_t1 = l_t1 + 0.05 * (v1_s_p[oc_m] - t1_out[bi1][oc_m]).pow(2).mean()
        else:
            with torch.no_grad(), amp_ctx():
                h1_t, bp1_t, rs1_t = trunk_t.forward_trunk_with_base(rb1, rt1, rsc1, rr1, rtbl1, t0c1_t, rnecro=rn1, rdur=rdur1)
                vn1_t, vp1_t = t2_t.forward_root_from_base(h1_t, bp1_t, rs1_t, rsc1, rr1, t0c1_t, rspell=rsp1, rdur=rdur1)
                v1_t_log = (vn1_t if t1_node else vp1_t).float()
                v1_t_p = torch.sigmoid(v1_t_log)

            with amp_ctx():
                t0c1_s, _, _, _ = bank.eval_t0(t0_net, t1_set.rids[bi1])
                rsc1_c = canonicalize_rscal_global(rsc1, strip_money_from_nw=True)
                h1_s, bp1_s, rs1_s = trunk.forward_trunk_with_base(rb1, rt1, rsc1_c, rr1, rtbl1, t0c1_s, rnecro=rn1, rdur=rdur1)
                gscal1 = extract_global_scal(rsc1)
                z0_1 = torch.zeros(len(bi1), D_EMB, device=dev, dtype=gscal1.dtype)
                fgb1 = gen_bundle.post_film(gscal1, z0_1, z0_1)
                pidx1 = torch.arange(len(bi1), device=dev, dtype=torch.int32)
                v1_s_log = adapter.forward_root_logits(
                    h1_s, bp1_s, rs1_s, rsc1_c, rr1, t0c1_s, pidx1, rsp1, gscal1, fgb1, rdur=rdur1, pos_value=pos_value
                ).float()
                v1_s_p = torch.sigmoid(v1_s_log)

            l_t1 = 2.5 * (v1_s_p - v1_t_p).pow(2).mean() + 0.25 * (v1_s_log - v1_t_log).pow(2).mean()
            sr_m = t1_has_search[bi1]
            if bool(sr_m.any()):
                l_t1 = l_t1 + 0.25 * (v1_s_p[sr_m] - t1_targets[bi1][sr_m]).pow(2).mean()
            oc_m = t1_has_out[bi1]
            if bool(oc_m.any()):
                l_t1 = l_t1 + 0.15 * (v1_s_p[oc_m] - t1_out[bi1][oc_m]).pow(2).mean()
        l_t1_scaled = float(args.t1_weight) * l_t1
        scaler.scale(l_t1_scaled).backward()

        # --- Stream 2: T2 distillation (prior KL + kid value MSE + node value MSE) ---
        b2_n = min(max(t2_batch_sz // 2, 1), len(valid_t2_idx)) if use_cf else min(t2_batch_sz, len(valid_t2_idx))
        bi2_pos = torch.randint(len(valid_t2_idx), (b2_n,), generator=g_t2, device=dev)
        bi2 = valid_t2_idx[bi2_pos]
        t0c2_t, t0s2_t, rtbl2, rn2 = bank.eval_t0(t0_t, t2_set.rids[bi2])
        rb2 = t2_set.rboard[bi2].to(torch.int32)
        rt2 = t2_set.rterr[bi2].to(torch.int32)
        rr2 = t2_set.rreinf[bi2].float()
        rsc2 = t2_set.rscal[bi2]
        nf2 = t2_set.nfinal[bi2].to(torch.int32)
        nfl2 = t2_set.nflags[bi2].to(torch.int32)
        nr2 = t2_set.nreinf[bi2].float()
        nsc2 = t2_set.nscal[bi2]
        rdur2 = t2_set.rdur[bi2]
        ndur2 = t2_set.ndur[bi2]
        nsp2 = t2_set.nspell[bi2]
        rec_of, kid_idx = t2_set.batch(bi2)
        kflat = t2_set.kflat[kid_idx].long()
        stage_b2 = t2_set.stage_t[bi2]
        g_cell2 = torch.where(L.is_joint_stage_tensor(stage_b2[rec_of]), torch.zeros_like(rec_of), t2_set.kcell[kid_idx].long())

        if use_cf:
            nb2 = len(bi2)
            rsc2_cf, nsc2_cf, _ = perturb_global_scalars_cf(
                rsc2, nsc2, generator=g_cf, p_cf=1.0, p_score_perturb=cf_score_prob
            )
            with torch.no_grad(), amp_ctx():
                h2_t, bp2_t, _ = trunk_t.forward_trunk_with_base(rb2, rt2, rsc2, rr2, rtbl2, t0c2_t, rnecro=rn2, rdur=rdur2)
                lg2_to, vl2_to, v2_to_log, _ = t2_t(
                    h2_t, rb2, rt2, rtbl2, t0c2_t, t0s2_t, nf2, nfl2, nr2, nsc2,
                    rnecro=rn2, base_p=bp2_t, need_ehead=False, rdur=rdur2, ndur=ndur2, nspell=nsp2,
                )
                lt_ko = lg2_to[rec_of, kflat].float()
                vt_ko = torch.sigmoid(vl2_to[rec_of, kflat].float())
                v2_to_p = torch.sigmoid(v2_to_log.float())

                h2_tc, bp2_tc, _ = trunk_t.forward_trunk_with_base(rb2, rt2, rsc2_cf, rr2, rtbl2, t0c2_t, rnecro=rn2, rdur=rdur2)
                lg2_tc, vl2_tc, v2_tc_log, _ = t2_t(
                    h2_tc, rb2, rt2, rtbl2, t0c2_t, t0s2_t, nf2, nfl2, nr2, nsc2_cf,
                    rnecro=rn2, base_p=bp2_tc, need_ehead=False, rdur=rdur2, ndur=ndur2, nspell=nsp2,
                )
                lt_kc = lg2_tc[rec_of, kflat].float()
                vt_kc = torch.sigmoid(vl2_tc[rec_of, kflat].float())
                v2_tc_p = torch.sigmoid(v2_tc_log.float())

            with amp_ctx():
                t0c2_s, t0s2_s, _, _ = bank.eval_t0(t0_net, t2_set.rids[bi2])
                rsc2_c = canonicalize_rscal_global(rsc2, strip_money_from_nw=True)
                h2_s, bp2_s, _ = trunk.forward_trunk_with_base(rb2, rt2, rsc2_c, rr2, rtbl2, t0c2_s, rnecro=rn2, rdur=rdur2)
                gscal2_b = torch.cat([extract_global_scal(rsc2), extract_global_scal(rsc2_cf)], dim=0)
                z0_2b = torch.zeros(2 * nb2, D_EMB, device=dev, dtype=gscal2_b.dtype)
                fgb2_b = gen_bundle.post_film(gscal2_b, z0_2b, z0_2b)
                hidx2_base = torch.arange(nb2, device=dev, dtype=torch.int32)
                hidx2_b = torch.cat([hidx2_base, hidx2_base], dim=0)
                lg2_sb, vl2_sb, v2_sb_log, _ = adapter.forward_t2_dense(
                    h2_s, bp2_s, t0c2_s, t0s2_s, rtbl2, hidx2_b,
                    torch.cat([nf2, nf2], dim=0), torch.cat([nfl2, nfl2], dim=0),
                    torch.cat([nr2, nr2], dim=0), torch.cat([nsc2, nsc2_cf], dim=0),
                    fgb2_b, rnecro=rn2, rdur=rdur2,
                    ndur=torch.cat([ndur2, ndur2], dim=0), nspell=torch.cat([nsp2, nsp2], dim=0),
                    need_ehead=False,
                )
                ls_ko = lg2_sb[rec_of, kflat].float()
                ls_kc = lg2_sb[rec_of + nb2, kflat].float()
                vs_ko = torch.sigmoid(vl2_sb[rec_of, kflat].float())
                vs_kc = torch.sigmoid(vl2_sb[rec_of + nb2, kflat].float())
                v2_so_p = torch.sigmoid(v2_sb_log[:nb2].float())
                v2_sc_p = torch.sigmoid(v2_sb_log[nb2:].float())

            lt_k = torch.cat([lt_ko, lt_kc], dim=0)
            ls_k = torch.cat([ls_ko, ls_kc], dim=0)
            vt_k = torch.cat([vt_ko, vt_kc], dim=0)
            vs_k = torch.cat([vs_ko, vs_kc], dim=0)
            v2_t_p = torch.cat([v2_to_p, v2_tc_p], dim=0)
            v2_s_p = torch.cat([v2_so_p, v2_sc_p], dim=0)
            grp2_o = rec_of * CELLS + g_cell2
            grp2 = torch.cat([grp2_o, grp2_o + nb2 * CELLS], dim=0)
            ng2 = 2 * nb2 * CELLS
        else:
            with torch.no_grad(), amp_ctx():
                h2_t, bp2_t, _ = trunk_t.forward_trunk_with_base(rb2, rt2, rsc2, rr2, rtbl2, t0c2_t, rnecro=rn2, rdur=rdur2)
                lg2_t, vl2_t, v2_t_log, _ = t2_t(
                    h2_t, rb2, rt2, rtbl2, t0c2_t, t0s2_t, nf2, nfl2, nr2, nsc2,
                    rnecro=rn2, base_p=bp2_t, need_ehead=False, rdur=rdur2, ndur=ndur2, nspell=nsp2,
                )
                lt_k = lg2_t[rec_of, kflat].float()
                vt_k = torch.sigmoid(vl2_t[rec_of, kflat].float())
                v2_t_p = torch.sigmoid(v2_t_log.float())

            with amp_ctx():
                t0c2_s, t0s2_s, _, _ = bank.eval_t0(t0_net, t2_set.rids[bi2])
                rsc2_c = canonicalize_rscal_global(rsc2, strip_money_from_nw=True)
                h2_s, bp2_s, _ = trunk.forward_trunk_with_base(rb2, rt2, rsc2_c, rr2, rtbl2, t0c2_s, rnecro=rn2, rdur=rdur2)
                gscal2 = extract_global_scal(rsc2)
                z0_2 = torch.zeros(len(bi2), D_EMB, device=dev, dtype=gscal2.dtype)
                fgb2 = gen_bundle.post_film(gscal2, z0_2, z0_2)
                hidx2 = torch.arange(len(bi2), device=dev, dtype=torch.int32)
                lg2_s, vl2_s, v2_s_log, _ = adapter.forward_t2_dense(
                    h2_s, bp2_s, t0c2_s, t0s2_s, rtbl2, hidx2, nf2, nfl2, nr2, nsc2, fgb2,
                    rnecro=rn2, rdur=rdur2, ndur=ndur2, nspell=nsp2, need_ehead=False,
                )
                ls_k = lg2_s[rec_of, kflat].float()
                vs_k = torch.sigmoid(vl2_s[rec_of, kflat].float())
                v2_s_p = torch.sigmoid(v2_s_log.float())
            grp2 = rec_of * CELLS + g_cell2
            ng2 = len(bi2) * CELLS

        # Vectorized per-cell softmax KL + per-group centered kid-logit MSE (`#131.1`)
        cnt_g = torch.zeros(ng2, device=dev, dtype=torch.int64).index_add_(0, grp2, torch.ones_like(grp2))
        n_active_g = (cnt_g >= 2).sum().float().clamp_min(1.0)
        max_t = torch.full((ng2,), -1e9, device=dev).scatter_reduce_(0, grp2, lt_k, reduce="amax", include_self=True)
        max_s = torch.full((ng2,), -1e9, device=dev).scatter_reduce_(0, grp2, ls_k, reduce="amax", include_self=True)
        et_k = torch.exp(lt_k - max_t[grp2])
        es_k = torch.exp(ls_k - max_s[grp2])
        sum_t = torch.zeros(ng2, device=dev).index_add_(0, grp2, et_k).clamp_min(1e-9)
        sum_s = torch.zeros(ng2, device=dev).index_add_(0, grp2, es_k).clamp_min(1e-9)
        lpt = (lt_k - max_t[grp2]) - torch.log(sum_t[grp2])
        lps = (ls_k - max_s[grp2]) - torch.log(sum_s[grp2])
        pt = torch.exp(lpt)
        l_kl = (pt * (lpt - lps)).sum() / n_active_g
        # Per-group mean-centered kid-logit MSE gives O(1) spatial policy gradient near ties!
        cnt_gf = cnt_g.float().clamp_min(1.0)
        mean_t = torch.zeros(ng2, device=dev).index_add_(0, grp2, lt_k) / cnt_gf
        mean_s = torch.zeros(ng2, device=dev).index_add_(0, grp2, ls_k) / cnt_gf
        act_k = (cnt_g[grp2] >= 2).float()
        l_klog = (((ls_k - mean_s[grp2]) - (lt_k - mean_t[grp2])).pow(2) * act_k).sum() / act_k.sum().clamp_min(1.0)
        l_kv = 2.5 * (vs_k - vt_k).pow(2).mean()
        l_v2 = 2.5 * (v2_s_p - v2_t_p).pow(2).mean()
        if use_cf and cf_delta_w > 0.0:
            l_kv = l_kv + 2.5 * cf_delta_w * ((vs_kc - vs_ko) - (vt_kc - vt_ko)).pow(2).mean()
            l_v2 = l_v2 + 2.5 * cf_delta_w * ((v2_sc_p - v2_so_p) - (v2_tc_p - v2_to_p)).pow(2).mean()
        l_t2 = float(args.prior_weight) * (15.0 * l_kl + 0.5 * l_klog) + float(args.value_weight) * (l_kv + l_v2)
        scaler.scale(l_t2).backward()

        # --- Stream 3: Shift-invariant Energy distillation ---
        l_en_val = 0.0
        if float(args.energy_weight) > 0.0 and len(valid_eg_cpu) > 0:
            gb_np = rng_np.choice(valid_eg_cpu, size=min(e_batch_sz, len(valid_eg_cpu)), replace=False)
            g_cpu = torch.from_numpy(gb_np.astype(np.int64))
            rids_r, rboard_r, rterr_r, rreinf_r, rscal_r = es.root_rows_dev(g_cpu)
            _, rdur_r = es._gather_spell_rows_dev(es.root_cpu[g_cpu])
            t0c_rt, _, rtbl_r, rnecro_r = bank.eval_t0(t0_t, rids_r)

            # Cap kids per group to 64 (top-32 by visits + random remainder) to stay comfortably <= 4 GiB VRAM
            c_rows_l, grp_l = [], []
            for loc_g, gid in enumerate(gb_np):
                off_g = int(es.off_cpu[gid])
                nk_g = int(es.nkids_cpu[gid])
                c_all = es.child_cpu[off_g : off_g + nk_g].numpy()
                if nk_g > 64:
                    vis_g = es.visits_cpu_np[c_all]
                    top_ord = np.argsort(-vis_g, kind="stable")
                    keep_top = top_ord[:32]
                    rem = top_ord[32:]
                    keep_rem = rng_np.choice(rem, size=32, replace=False)
                    c_all = c_all[np.concatenate([keep_top, keep_rem])]
                c_rows_l.append(torch.from_numpy(c_all))
                grp_l.append(torch.full((len(c_all),), loc_g, dtype=torch.long))
            c_rows = torch.cat(c_rows_l)
            grp_e = torch.cat(grp_l).to(dev)
            nf_c, nfl_c, nr_c, nsc_c = es._gather_rows_dev(c_rows, include_rids=False)
            nsp_c, ndur_c = es._gather_spell_rows_dev(c_rows)

            if use_cf:
                rscal_rcf, nsc_ccf, _, child_keep = perturb_global_scalars_cf(
                    rscal_r, nsc_c, grp=grp_e, generator=g_cf, p_cf=1.0, p_score_perturb=cf_score_prob
                )
                grp_cf = grp_e[child_keep]
                nf_cf = nf_c[child_keep]
                nfl_cf = nfl_c[child_keep]
                nr_cf = nr_c[child_keep]
                nsc_cf_k = nsc_ccf[child_keep]
                nsp_cf = nsp_c[child_keep] if nsp_c is not None else None
                ndur_cf = ndur_c[child_keep] if ndur_c is not None else None

                with torch.no_grad(), amp_ctx():
                    h_et, bp_et, _ = trunk_t.forward_trunk_with_base(rboard_r, rterr_r, rscal_r, rreinf_r, rtbl_r, t0c_rt, rnecro=rnecro_r, rdur=rdur_r)
                    e_t = t2_t.forward_energy_factored(
                        h_et, bp_et, t0c_rt, rtbl_r, grp_e, nf_c, nfl_c, nsc_c, nr_c,
                        rnecro_roots=rnecro_r, rdur_roots=rdur_r, nspell=nsp_c, ndur=ndur_c,
                    ).float()
                    h_etc, bp_etc, _ = trunk_t.forward_trunk_with_base(rboard_r, rterr_r, rscal_rcf, rreinf_r, rtbl_r, t0c_rt, rnecro=rnecro_r, rdur=rdur_r)
                    e_tc = t2_t.forward_energy_factored(
                        h_etc, bp_etc, t0c_rt, rtbl_r, grp_cf, nf_cf, nfl_cf, nsc_cf_k, nr_cf,
                        rnecro_roots=rnecro_r, rdur_roots=rdur_r, nspell=nsp_cf, ndur=ndur_cf,
                    ).float()

                with amp_ctx():
                    t0c_rs, _, _, _ = bank.eval_t0(t0_net, rids_r)
                    rsc_rc = canonicalize_rscal_global(rscal_r, strip_money_from_nw=True)
                    h_es, bp_es, _ = trunk.forward_trunk_with_base(rboard_r, rterr_r, rsc_rc, rreinf_r, rtbl_r, t0c_rs, rnecro=rnecro_r, rdur=rdur_r)
                    gscal_r = extract_global_scal(rscal_r)
                    gscal_rcf = extract_global_scal(rscal_rcf)
                    z0_r = torch.zeros(len(gb_np), D_EMB, device=dev, dtype=gscal_r.dtype)
                    fgb_r = gen_bundle.post_film(gscal_r, z0_r, z0_r)
                    fgb_rcf = gen_bundle.post_film(gscal_rcf, z0_r, z0_r)
                    e_s = adapter.forward_energy_factored(
                        h_es, bp_es, t0c_rs, rtbl_r, grp_e, nf_c, nfl_c, nsc_c, nr_c,
                        fgb_r, rnecro_roots=rnecro_r, rdur_roots=rdur_r, nspell=nsp_c, ndur=ndur_c,
                    ).float()
                    e_sc = adapter.forward_energy_factored(
                        h_es, bp_es, t0c_rs, rtbl_r, grp_cf, nf_cf, nfl_cf, nsc_cf_k, nr_cf,
                        fgb_rcf, rnecro_roots=rnecro_r, rdur_roots=rdur_r, nspell=nsp_cf, ndur=ndur_cf,
                    ).float()
                l_en_core = (
                    0.5 * _energy_distill_loss(e_s, e_t, grp_e, len(gb_np), var_match_w=5e-3)
                    + 0.5 * _energy_distill_loss(e_sc, e_tc, grp_cf, len(gb_np), var_match_w=5e-3)
                )
                if cf_delta_w > 0.0:
                    l_en_core = l_en_core + 0.5 * cf_delta_w * _energy_cf_delta_loss(
                        e_s[child_keep], e_sc, e_t[child_keep], e_tc, grp_cf, len(gb_np)
                    )
                l_en = float(args.energy_weight) * 2.5 * l_en_core
            else:
                with torch.no_grad(), amp_ctx():
                    h_et, bp_et, _ = trunk_t.forward_trunk_with_base(rboard_r, rterr_r, rscal_r, rreinf_r, rtbl_r, t0c_rt, rnecro=rnecro_r, rdur=rdur_r)
                    e_t = t2_t.forward_energy_factored(
                        h_et, bp_et, t0c_rt, rtbl_r, grp_e, nf_c, nfl_c, nsc_c, nr_c,
                        rnecro_roots=rnecro_r, rdur_roots=rdur_r, nspell=nsp_c, ndur=ndur_c,
                    ).float()

                with amp_ctx():
                    t0c_rs, _, _, _ = bank.eval_t0(t0_net, rids_r)
                    rsc_rc = canonicalize_rscal_global(rscal_r, strip_money_from_nw=True)
                    h_es, bp_es, _ = trunk.forward_trunk_with_base(rboard_r, rterr_r, rsc_rc, rreinf_r, rtbl_r, t0c_rs, rnecro=rnecro_r, rdur=rdur_r)
                    gscal_r = extract_global_scal(rscal_r)
                    z0_r = torch.zeros(len(gb_np), D_EMB, device=dev, dtype=gscal_r.dtype)
                    fgb_r = gen_bundle.post_film(gscal_r, z0_r, z0_r)
                    e_s = adapter.forward_energy_factored(
                        h_es, bp_es, t0c_rs, rtbl_r, grp_e, nf_c, nfl_c, nsc_c, nr_c,
                        fgb_r, rnecro_roots=rnecro_r, rdur_roots=rdur_r, nspell=nsp_c, ndur=ndur_c,
                    ).float()
                l_en = float(args.energy_weight) * 2.5 * _energy_distill_loss(e_s, e_t, grp_e, len(gb_np), var_match_w=5e-3)
            scaler.scale(l_en).backward()
            l_en_val = float(l_en.detach())

        if float(args.grad_clip) > 0.0:
            scaler.unscale_(opt)
            for ps in clip_lists:
                torch.nn.utils.clip_grad_norm_(ps, float(args.grad_clip))
        scaler.step(opt)
        scaler.update()
        sched.step()

        # SWA accumulation over final 30% of steps (trainable parameters ONLY — never touch BN buffers!)
        if step >= swa_start_step:
            if swa_state is None:
                swa_state = {
                    tag: {k: p.detach().float().clone() for k, p in mod.named_parameters() if p.requires_grad}
                    for tag, mod in trainable_mods
                }
                swa_count = 1
            else:
                swa_count += 1
                for tag, mod in trainable_mods:
                    p_map = dict(mod.named_parameters())
                    for k, acc in swa_state[tag].items():
                        acc.add_(p_map[k].detach().float())

        if (step + 1) % log_every == 0 or step == 0 or (step + 1) == steps:
            print(
                f"  step {step + 1}/{steps}: l_t1={float(l_t1.detach()):.4f} "
                f"l_kl={float(l_kl.detach()):.4f} l_kv={float(l_kv.detach()):.4f} "
                f"l_v2={float(l_v2.detach()):.4f} l_en={l_en_val:.4f} lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )

        if eval_every > 0 and fixed_holdout_dir and (step + 1) % eval_every == 0 and (step + 1) < steps:
            ho_mid = evaluate_split_global_vs_teacher(
                t0_t, trunk_t, t2_t, t0_net, trunk, t2, gen_bundle.post_film,
                fixed_holdout_dir, dev, t1_node=t1_node, max_t1=2048, max_t2=2048, max_e=256,
            )
            print(f"  step {step + 1}/{steps} fixed_holdout MID:", json.dumps(ho_mid), flush=True)

    if swa_state is not None and swa_count > 1:
        with torch.no_grad():
            for tag, mod in trainable_mods:
                p_map = dict(mod.named_parameters())
                for k, acc in swa_state[tag].items():
                    p_map[k].copy_((acc / float(swa_count)).to(dtype=p_map[k].dtype))
        print(f"Phase-0 SWA swapped in ({swa_count} checkpoints)", flush=True)

    # Assert ZERO BatchNorm drift!
    bn_crc_after = L._bn_stats_crc(trunk.net, t2, t0_net, gen_bundle)
    assert int(bn_crc_before) == int(bn_crc_after), (
        f"Phase-0 distillation mutated BN stats! {bn_crc_before} != {bn_crc_after}"
    )

    # Zero untrained other_boards_b/techline_ctx columns in post_film.fc1 so Phase-1 step 0 has
    # exact 0.0 shock when nonzero techline_ctx/other_boards_b first appear (#136)
    with torch.no_grad():
        gen_bundle.post_film.fc1.weight[:, GLOBAL_SCAL_DIM:].zero_()

    # Sync BoardSummarizer spell_enc with trained t2.spell_enc
    gen_bundle.board_sum.spell_enc.load_state_dict(t2.spell_enc.state_dict(), strict=True)

    ho_after = None
    if fixed_holdout_dir:
        ho_after = evaluate_split_global_vs_teacher(
            t0_t, trunk_t, t2_t, t0_net, trunk, t2, gen_bundle.post_film,
            fixed_holdout_dir, dev, t1_node=t1_node, max_t1=0, max_t2=0, max_e=512,
        )
        print("phase0 fixed_holdout AFTER:", json.dumps(ho_after), flush=True)

    # Save weights + warm opt.pt (`#131.3`) + export ALL 7 ONNX graphs on CPU (opset 17, uint8_init == 0)
    os.makedirs(out_dir, exist_ok=True)
    t0_cpu = copy.deepcopy(t0_net).cpu().eval()
    trunk_cpu = copy.deepcopy(trunk).cpu().eval()
    if hasattr(t2, "last_y"):
        t2.last_y = None
    t2_cpu = copy.deepcopy(t2).cpu().eval()
    gen_cpu = copy.deepcopy(gen_bundle).cpu().eval()

    # Carry over warm AdamW state (252 pretrained params + post_film state) into `out_dir/opt.pt`
    opt_payload_out = None
    opt_src_cands = []
    if getattr(args, "opt_init", ""):
        opt_src_cands.append(args.opt_init)
    if getattr(args, "init", ""):
        opt_src_cands.append(os.path.join(os.path.dirname(args.init), "opt.pt"))
    opt_src_cands.append(os.path.join(teacher_dir, "opt.pt"))
    for opt_cand in opt_src_cands:
        if opt_cand and os.path.exists(opt_cand):
            raw_opt = torch.load(opt_cand, map_location="cpu", weights_only=False)
            p_names_flat = [nm for grp_n in raw_opt.get("compat", {}).get("param_names", []) for nm in grp_n]
            if any(nm.startswith("gen.") for nm in p_names_flat):
                opt_payload_out = copy.deepcopy(raw_opt)
            else:
                opt_payload_out, _ = UG.remap_opt_payload(raw_opt, t0_cpu, trunk_cpu.net, t2_cpu, gen_cpu)
            # Merge freshly warmed `gen.post_film.*` AdamW moments from Phase-0 distill opt
            opt_distill_sd = opt.state_dict()
            film_name_to_state = {}
            for _tag, nps, _lr_g in param_sets:
                if _tag != "film":
                    continue
                for nm, p_obj in nps:
                    st_p = opt.state.get(p_obj)
                    if st_p:
                        film_name_to_state[nm] = {
                            sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else copy.deepcopy(sv))
                            for sk, sv in st_p.items()
                        }
            if film_name_to_state and opt_payload_out is not None:
                c_out = opt_payload_out["compat"]
                sd_out = opt_payload_out["state_dict"]
                for g_names, pg in zip(c_out["param_names"], sd_out["param_groups"]):
                    for nm, pid in zip(g_names, pg["params"]):
                        if nm in film_name_to_state:
                            st_c = film_name_to_state[nm]
                            if "step" in st_c and torch.is_tensor(st_c["step"]):
                                st_c["step"] = st_c["step"].to(device="cpu", dtype=torch.float32)
                            sd_out["state"][pid] = st_c
                c_out["bn_stats_crc"] = int(bn_crc_after)
            break

    meta_out = {
        "arb_roster": True,
        "t1_split_world": True,
        "t1_split_global": True,
        "generaling_enabled": True,
        "b_max": B_MAX,
        "film_dim": 2 * int(t2_cpu.ch),
        "ctx_dim": GEN_CTX_DIM,
        "in_graph_post_film": True,
        "t1_arch": args.t1_arch,
        "arch": args.arch,
        "t1_node": bool(t1_node),
        "norm": "bn",
        "gpool": True,
        "gpool_se": True,
        "kid_move_gather": bool(t2_cpu.move_gather is not None),
        "energy_arch": t2_cpu.energy_arch,
        "lv_slots": ls,
        "n_global_scalars": ns,
        "d_unit": d_unit,
        "dur_feat_dim": int(t2_cpu.dur_feat_dim),
        "flags_dim": int(t2_cpu.flags_dim),
        "distill_teacher": os.path.abspath(teacher_dir),
        "distill_cf": bool(use_cf),
        "distill_cf_delta_weight": float(cf_delta_w) if use_cf else 0.0,
        "distill_cf_score_prob": float(cf_score_prob) if use_cf else 0.0,
        "trunk_lr_scale": eff_trunk_scale,
        "bn_stats_crc": int(bn_crc_after),
        "opt_warm_saved": opt_payload_out is not None,
        "steps": steps,
        "train_seconds": time.time() - t0_start,
        "fixed_holdout_before": ho_before,
        "fixed_holdout": ho_after,
    }
    export_split_global_checkpoint(
        t0_cpu, trunk_cpu, t2_cpu, gen_cpu, out_dir,
        pos_value=pos_value, meta_out=meta_out, opt_payload=opt_payload_out, fp16_io=True,
    )
    return meta_out


# =============================================================================
# 9. Split-Global Checkpoint Export & Full Joint RL Trainer (`--t1-split-global`)
# =============================================================================
def export_split_global_checkpoint(
    t0_net,
    trunk,
    t2,
    gen_bundle,
    out_dir,
    pos_value=True,
    meta_out=None,
    opt_payload=None,
    value_prior_tau=0.0,
    fp16_io=True,
    k_pack_v2=None,
):
    """Save weights (`t0.pt`, `net.pt`, `t2.pt`, `gen.pt`, optional `opt.pt`), export all 7 static
    Split-Global + Generaling ONNX graphs (`t0.onnx`, `tier1_board.onnx`, `tier1_world_head.onnx`,
    `tier2.onnx`, `tier2_energy.onnx`, `gen_core.onnx`, `board_ebm.onnx`, opset 17, `uint8_init == 0`),
    and write `lattice.json` + `meta.json`."""
    assert_no_batchnorm(gen_bundle, "GeneralingBundle")
    os.makedirs(out_dir, exist_ok=True)

    t0_cpu = copy.deepcopy(t0_net).cpu().eval()
    trunk_cpu = copy.deepcopy(trunk).cpu().eval()
    if hasattr(t2, "last_y"):
        t2.last_y = None
    t2_cpu = copy.deepcopy(t2).cpu().eval()
    gen_cpu = copy.deepcopy(gen_bundle).cpu().eval()
    world_rspell_channels = int(getattr(t2_cpu, "world_rspell_channels", L.SPELL_CHANNELS))
    if k_pack_v2 is None:
        k_pack_v2 = (int(t2_cpu.lv_slots) >= L.LV_SLOTS_SPELLS_K108)
    else:
        k_pack_v2 = bool(k_pack_v2)

    torch.save(t0_cpu.state_dict(), os.path.join(out_dir, "t0.pt"))
    torch.save(trunk_cpu.net.state_dict(), os.path.join(out_dir, "net.pt"))
    torch.save(t2_cpu.state_dict(), os.path.join(out_dir, "t2.pt"))
    torch.save(gen_cpu.state_dict(), os.path.join(out_dir, "gen.pt"))
    if opt_payload is not None:
        torch.save(opt_payload, os.path.join(out_dir, "opt.pt"))

    f_w = L.fold_t2_arb_weights(t2_cpu)
    L.export_t0_onnx_folded(t0_cpu, t2_cpu, os.path.join(out_dir, "t0.onnx"), "cpu", folded=f_w)
    L._check_onnx_no_uint8_init(os.path.join(out_dir, "t0.onnx"))
    export_split_global_board_onnx(
        trunk_cpu, t2_cpu, out_dir, post_film=gen_cpu.post_film, dev="cpu",
        pos_value=pos_value, folded=f_w, fp16_io=fp16_io, k_pack_v2=k_pack_v2,
    )
    export_gen_core_onnx(gen_cpu, os.path.join(out_dir, "gen_core.onnx"), dev="cpu", fp16_io=fp16_io)
    export_board_ebm_onnx(gen_cpu, os.path.join(out_dir, "board_ebm.onnx"), dev="cpu", fp16_io=fp16_io)

    lat_json = {
        "c_trunk": int(trunk_cpu.net.ch),
        "trunk_gather": True,
        "arb_roster": True,
        "t0_ctx_dim": L.T0_CTX_DIM,
        "t0_slot_dim": L.T0_SLOT_DIM,
        "lv_slots": int(t2_cpu.lv_slots),
        "n_global_scalars": int(t2_cpu.n_scalars),
        "per_side_necro": bool(t2_cpu.per_side_necro),
        "d_unit": int(t2_cpu.d_unit),
        "d_unit_pad": L.d_unit_pad_for(int(t2_cpu.d_unit)),
        "max_roster_slots": L.MAX_ROSTER_SLOTS,
        "max_kids": L.ARB_MAX_KIDS,
        "lview": True,
        "lview_v2": True,
        "t1_split_world": True,
        "t1_split_global": True,
        "generaling_enabled": True,
        "b_max": B_MAX,
        "film_dim": 2 * int(t2_cpu.ch),
        "ctx_dim": GEN_CTX_DIM,
        "in_graph_post_film": True,
        "pool_h128_dim": 2 * int(trunk_cpu.net.ch),
        "adv_necro_sel": True,
        "spells_enabled": True,
        "num_spells": L.NUM_SPELLS,
        "world_rspell_channels": int(world_rspell_channels),
        "dur_feat_dim": int(t2_cpu.dur_feat_dim),
        "flags_dim": int(t2_cpu.flags_dim),
        "arb_folded": True,
        "c_hs": int(t2_cpu.ch),
        "arb_compact": True,
        "split_ehead": True,
        "ut0_pack_dim": L.ut0_pack_dim(int(t2_cpu.ch), d_unit=int(t2_cpu.d_unit)),
    }
    if k_pack_v2:
        lat_json["k_pack_v2"] = True
    if float(value_prior_tau) > 0.0:
        lat_json["value_prior_tau"] = float(value_prior_tau)
    with open(os.path.join(out_dir, "lattice.json"), "w") as f:
        json.dump(lat_json, f)

    if meta_out is not None:
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta_out, f, indent=1)
    return lat_json


def _split_global_losses_arb(
    t0_net, trunk, adapter, post_film, ds, idx,
    grad_trunk=True, node_visit_n0=0.0,
    gctx=None, techline_enc=None, techline_grad_scale=0.0,
):
    """Exact Split-Global equivalent of `L.losses_arb`: canonicalizes `rscal` globals (stripping
    `0.5*(r0-r1)` from `rscal[5]`), computes per-row `film_gb = post_film(global_scal, 0, techline_ctx)`
    (with live `techline_enc` recomputation when `gctx` is present), and evaluates T2 via
    `SplitGlobalT2Adapter.forward_t2_dense`."""
    rids = ds.rids[idx]
    rboard = ds.rboard[idx].to(torch.int32)
    rterr = ds.rterr[idx].to(torch.int32)
    rreinf = ds.rreinf[idx].float()
    rscal = ds.rscal[idx]
    nfinal = ds.nfinal[idx].to(torch.int32)
    nflags = ds.nflags[idx].to(torch.int32)
    nreinf = ds.nreinf[idx].float()
    nscal = ds.nscal[idx]
    has_sp = bool(getattr(ds, "has_spells", False))
    rdur = ds.rdur[idx] if has_sp else None
    nspell = ds.nspell[idx] if has_sp else None
    ndur = ds.ndur[idx] if has_sp else None

    rscal_c = canonicalize_rscal_global(rscal, strip_money_from_nw=True)
    with torch.set_grad_enabled(grad_trunk and torch.is_grad_enabled()):
        t0_ctx, t0_slot, rtbl, rnecro = ds.bank.eval_t0(t0_net, rids)
        h, base_p, _ = trunk.forward_trunk_with_base(
            rboard, rterr, rscal_c, rreinf, rtbl, t0_ctx, rnecro=rnecro, rdur=rdur
        )
    gscal = extract_global_scal(rscal)
    z0 = torch.zeros(len(idx), D_EMB, device=rscal.device, dtype=gscal.dtype)
    tctx = _resolve_tctx(gctx, techline_enc, idx, rscal.device, gscal.dtype, grad_scale=techline_grad_scale)
    fgb = post_film(gscal, z0, tctx)
    hidx = torch.arange(len(idx), device=rscal.device, dtype=torch.int32)
    logit, vlog, v, _ = adapter.forward_t2_dense(
        h, base_p, t0_ctx, t0_slot, rtbl, hidx, nfinal, nflags, nreinf, nscal, fgb,
        rnecro=rnecro, rdur=rdur, ndur=ndur, nspell=nspell, need_ehead=False,
    )

    rec_of, kid = ds.batch(idx)
    flat = ds.kflat[kid].long()
    lg = logit[rec_of, flat]
    vl = vlog[rec_of, flat]
    if getattr(ds, "has_kdst", False):
        lg, vl = adapter.t2.add_explicit_move_gather(
            adapter.t2.last_y, rec_of, ds.ksrc[kid], ds.kslot[kid], ds.kdst[kid], lg, vl
        )
    adapter.t2.last_y = None
    stage_b_u8 = ds.stage_t[idx]
    group_cell = torch.where(L.is_joint_stage_tensor(stage_b_u8[rec_of]), 0, ds.kcell[kid].long())
    group = rec_of * CELLS + group_cell
    ng = len(idx) * CELLS
    lp = L.group_log_softmax(lg, group, ng)
    with L._fp32():
        kn = ds.kn[kid]
        tot = torch.zeros(ng, device=lg.device).index_add_(0, group, kn)
        tgt = kn / tot[group].clamp(min=1e-9)
        tau_spec = getattr(ds, "stage_tau", None)
        if tau_spec is not None and any(float(v_) > 0.0 for v_ in tau_spec):
            nb_tau = len(idx)
            tau_vals = tuple(float(x) for x in tau_spec) + (0.0,) * max(0, 10 - len(tau_spec))
            tau_key = (tau_vals[:10], str(lg.device))
            tau_cache = getattr(ds, "_tau_tbl_cache", None)
            if tau_cache is not None and tau_cache[0] == tau_key:
                tau_tbl = tau_cache[1]
            else:
                tau_tbl = torch.tensor(tau_key[0], device=lg.device, dtype=torch.float32)
                ds._tau_tbl_cache = (tau_key, tau_tbl)
            if getattr(ds, "is_t2", None) is not None:
                rec_is_t2 = ds.is_t2[idx]
            else:
                rec_is_t2 = torch.full((nb_tau,), getattr(ds, "sub", None) == "t2", dtype=torch.bool, device=lg.device)
            ds_sink = getattr(ds, "sink", None)
            rec_sink = ds_sink[idx] if ds_sink is not None else torch.zeros(nb_tau, dtype=torch.bool, device=lg.device)
            stage_l = stage_b_u8.long()
            tau_rec = torch.where(stage_l < 10, tau_tbl[stage_l.clamp(0, 9)], torch.zeros(nb_tau, device=lg.device, dtype=torch.float32))
            retau_rec = rec_is_t2 & rec_sink & (tau_rec > 0.0)
            retau_kid = retau_rec[rec_of]
            pos = kn > 0
            retau_pos = retau_kid & pos
            tau_k = torch.where(retau_kid, tau_rec[rec_of], torch.ones_like(kn, dtype=torch.float32))
            log_w = (0.02 / tau_k) * torch.log(kn.float().clamp(min=1e-37))
            log_w = torch.where(retau_pos, log_w, torch.full_like(log_w, float("-inf")))
            m = torch.full((ng,), float("-inf"), device=lg.device, dtype=torch.float32).scatter_reduce(0, group, log_w, "amax")
            m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            w = torch.where(retau_pos, torch.exp(log_w - m_safe[group]), torch.zeros_like(log_w))
            s = torch.zeros(ng, device=lg.device, dtype=torch.float32).index_add_(0, group, w)
            tgt = torch.where(retau_kid, w / s[group].clamp(min=1e-9), tgt)

        supp = torch.zeros(ng, device=lg.device).index_add_(0, group, (kn > 0).float())
        cell_ok = (tot > 0) & (supp >= getattr(ds, "min_support", 1))
        tgt = tgt * cell_ok[group]
        km, qm = ds.kqok[kid], ds.qok[idx]
        kq = ds.kq[kid]
        use_per_rec = bool(getattr(ds, "per_record_norm", False))
        sw_spec = getattr(ds, "stage_weights", None)
        if sw_spec is not None and len(sw_spec) > 0 and all(v_ == sw_spec[0] and v_ > 0 for v_ in sw_spec):
            sw_spec = None
        if not use_per_rec and sw_spec is None:
            n_cells = cell_ok.sum().clamp(min=1)
            l_prior = -(tgt * lp).sum() / n_cells
            h_tgt = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / n_cells
            l_val = L.masked_bce(vl, kq, km)
            l_node = L.masked_bce(v, ds.q[idx], qm, vis=ds.rec_n[idx], visit_n0=node_visit_n0)
        else:
            nb = len(idx)
            if sw_spec is not None:
                stage_b = ds.stage_t[idx].long()
                sw_vals = list(sw_spec) + [1.0] * max(0, 10 - len(sw_spec))
                sw_tbl = torch.tensor(sw_vals[:10], device=lg.device, dtype=torch.float32)
                sw = sw_tbl[stage_b.clamp(0, 9)]
            else:
                sw = None
            kid_ce = -(tgt * lp)
            kid_h = -(tgt * torch.log(tgt.clamp(min=1e-9)))
            km_f = km.float()
            kq_safe = torch.where(km, kq, torch.zeros_like(kq))
            per_kid_val = L.vloss_elem(vl, kq_safe) * km_f
            if use_per_rec:
                rec_cells = cell_ok.view(nb, CELLS).sum(dim=1)
                rec_has_prior = rec_cells > 0
                rec_ce = torch.zeros(nb, device=lg.device, dtype=torch.float32).index_add_(0, rec_of, kid_ce)
                rec_h = torch.zeros(nb, device=lg.device, dtype=torch.float32).index_add_(0, rec_of, kid_h)
                rec_prior = rec_ce / rec_cells.clamp(min=1).float()
                rec_h_mean = rec_h / rec_cells.clamp(min=1).float()
                wp = sw * rec_has_prior.float() if sw is not None else rec_has_prior.float()
                wp_sum = wp.sum()
                l_prior = torch.where(wp_sum > 0, (rec_prior * wp).sum() / wp_sum.clamp(min=1e-9), lg.float().sum() * 0.0)
                h_tgt = torch.where(wp_sum > 0, (rec_h_mean * wp).sum() / wp_sum.clamp(min=1e-9), lg.new_zeros((), dtype=torch.float32))

                rec_kcnt = torch.zeros(nb, device=vl.device, dtype=torch.float32).index_add_(0, rec_of, km_f)
                rec_ksum = torch.zeros(nb, device=vl.device, dtype=torch.float32).index_add_(0, rec_of, per_kid_val)
                rec_has_val = rec_kcnt > 0
                rec_val = rec_ksum / rec_kcnt.clamp(min=1.0)
                wv = sw * rec_has_val.float() if sw is not None else rec_has_val.float()
                wv_sum = wv.sum()
                l_val = torch.where(wv_sum > 0, (rec_val * wv).sum() / wv_sum.clamp(min=1e-9), vl.float().sum() * 0.0)
            else:
                cell_w = (cell_ok.view(nb, CELLS).float() * sw[:, None]).sum()
                kid_sw = sw[rec_of]
                l_prior = torch.where(cell_w > 0, (kid_ce * kid_sw).sum() / cell_w.clamp(min=1e-9), lg.float().sum() * 0.0)
                h_tgt = torch.where(cell_w > 0, (kid_h * kid_sw).sum() / cell_w.clamp(min=1e-9), lg.new_zeros((), dtype=torch.float32))
                kid_vw = kid_sw * km_f
                kid_vw_sum = kid_vw.sum()
                l_val = torch.where(kid_vw_sum > 0, (per_kid_val * kid_sw).sum() / kid_vw_sum.clamp(min=1e-9), vl.float().sum() * 0.0)
            if sw is None:
                l_node = L.masked_bce(v, ds.q[idx], qm, vis=ds.rec_n[idx], visit_n0=node_visit_n0)
            else:
                q_safe = torch.where(qm, ds.q[idx], torch.zeros_like(v))
                per_node = L.vloss_elem(v, q_safe)
                qm_f = qm.float()
                if node_visit_n0 > 0.0:
                    nv_ = ds.rec_n[idx].float().clamp(min=0.0)
                    vw = nv_ / (nv_ + node_visit_n0)
                    vw_sum = (vw * qm_f).sum()
                    vw = torch.where(vw_sum > 1e-6, vw, torch.ones_like(vw))
                    wn = qm_f * vw * sw
                else:
                    wn = qm_f * sw
                wn_sum = wn.sum()
                l_node = torch.where(wn_sum > 0, (per_node * wn).sum() / wn_sum.clamp(min=1e-9), v.float().sum() * 0.0)
    return l_prior, l_val, l_node, h_tgt


def _split_global_energy_loss_arb(
    t0_net, trunk, adapter, post_film, es, g,
    grad_trunk=True, max_kids=None, backward_scale=None,
    amp_ctx=None, scaler=None, detach_body=False,
    gctx=None, techline_enc=None, techline_grad_scale=0.0,
):
    """Exact Split-Global equivalent of `L.energy_loss_arb`, propagating gradients into `trunk`,
    `t0_net`, `post_film`, and `t2` (respecting `detach_body`, `ENERGY_TARGET`, and `max_kids`)."""
    g_cpu = g.cpu() if g.device.type != "cpu" else g
    dev = es.visits.device
    if len(g_cpu) == 0:
        z = torch.zeros((), device=dev)
        return z, z
    ctx = amp_ctx if amp_ctx is not None else L._fp32
    kind = L.ENERGY_TARGET["kind"]
    v0_w = float(L.ENERGY_TARGET.get("v0_distill_weight", 0.0))
    v0_tau = float(L.ENERGY_TARGET.get("v0_tau", 0.05))
    use_subset = kind in ("boltz_ver_neg", "pairwise_ver")
    if use_subset:
        rng = L.ENERGY_TARGET.get("rng")
        if rng is None:
            rng = np.random.default_rng()
        if v0_w > 0.0:
            g_cpu, counts, nvers, nbads, rows_parts = L._energy_subset_batch(es, g_cpu, kind, rng, include_v0_extra=True)
        else:
            g_cpu, counts, nvers, rows_parts = L._energy_subset_batch(es, g_cpu, kind, rng)
            nbads = [c - nv for c, nv in zip(counts, nvers)]
        if len(g_cpu) == 0:
            z = torch.zeros((), device=dev)
            return z, z
        cnt_cpu = torch.tensor(counts, dtype=torch.int64)
    else:
        cnt_cpu = es.nkids_cpu[g_cpu]

    _, rboard_r, rterr_r, rreinf_r, rscal_r = es.root_rows_dev(g_cpu)
    _, rdur_r = es.root_spell_rows_dev(g_cpu)
    rids_r_cpu = es.rids_cpu[es.root_cpu[g_cpu]]
    rscal_rc = canonicalize_rscal_global(rscal_r, strip_money_from_nw=True)
    gscal_r = extract_global_scal(rscal_r)
    z0_r = torch.zeros(len(g_cpu), D_EMB, device=dev, dtype=gscal_r.dtype)
    tctx_r = _resolve_tctx(
        gctx, techline_enc, g_cpu, dev, gscal_r.dtype,
        grad_scale=0.0 if detach_body else techline_grad_scale,
    )

    use_grad_trunk = grad_trunk and not detach_body
    body_mods, body_modes = [], []
    if detach_body:
        t2 = adapter.t2
        ehead_set = set(t2.ehead.modules()) if hasattr(t2, "ehead") else set()
        body_mods = [m for m in list(t0_net.modules()) + list(trunk.modules()) + list(t2.modules()) + list(post_film.modules()) if m not in ehead_set]
        body_modes = [m.training for m in body_mods]
        for m in body_mods:
            m.training = False
    try:
        with torch.set_grad_enabled(use_grad_trunk and torch.is_grad_enabled()):
            with ctx():
                rt0_ctx_r, _, rtbl_r, rnecro_r = es.bank.eval_t0(t0_net, rids_r_cpu)
                h, base_p_r, _ = trunk.forward_trunk_with_base(
                    rboard_r, rterr_r, rscal_rc, rreinf_r, rtbl_r, rt0_ctx_r,
                    rnecro=rnecro_r, rdur=rdur_r,
                )
        with torch.set_grad_enabled((not detach_body) and torch.is_grad_enabled()):
            with ctx():
                fgb_r = post_film(gscal_r, z0_r, tctx_r)

        ng = max(len(g_cpu), 1)
        ranges = L.energy_chunks(cnt_cpu, max_kids) if max_kids else [(0, len(g_cpu))]
        decouple = backward_scale is not None and (not detach_body) and torch.is_grad_enabled() and (h.requires_grad or fgb_r.requires_grad)
        h_grad = torch.zeros_like(h) if (decouple and h.requires_grad) else None
        ctx_grad = torch.zeros_like(rt0_ctx_r) if (decouple and rt0_ctx_r.requires_grad) else None
        fgb_grad = torch.zeros_like(fgb_r) if (decouple and fgb_r.requires_grad) else None
        any_grad = False
        ce = torch.zeros((), device=dev)
        hf = torch.zeros((), device=dev)

        for a, b in ranges:
            gc_cpu, cc_cpu = g_cpu[a:b], cnt_cpu[a:b]
            if use_subset:
                grp_cpu = torch.repeat_interleave(torch.arange(b - a, dtype=torch.int64), cc_cpu)
                if len(grp_cpu) == 0:
                    continue
                rows_cpu = torch.from_numpy(np.concatenate(rows_parts[a:b]).astype(np.int64, copy=False))
            else:
                grp_cpu, rows_cpu = L._energy_chunk_rows_cpu(es, gc_cpu, cc_cpu)
                if len(rows_cpu) == 0:
                    continue
            grp_dev = grp_cpu.to(dev, non_blocking=True)
            rows_dev = rows_cpu.to(dev, non_blocking=True)
            nfinal_c, nflags_c, nreinf_c, nscal_c = es.child_rows_dev(rows_cpu)
            nspell_c, ndur_c = es.child_spell_rows_dev(rows_cpu)
            h_in = h[a:b].detach().requires_grad_(True) if (h_grad is not None) else h[a:b]
            ctx_in = rt0_ctx_r[a:b].detach().requires_grad_(True) if (ctx_grad is not None) else rt0_ctx_r[a:b]
            fgb_in = fgb_r[a:b].detach().requires_grad_(True) if (fgb_grad is not None) else fgb_r[a:b]
            rdur_chunk = rdur_r[a:b] if rdur_r is not None else None
            with ctx():
                e = adapter.forward_energy_factored(
                    h_in, base_p_r[a:b], ctx_in, rtbl_r[a:b], grp_dev,
                    nfinal_c, nflags_c, nscal_c, nreinf_c, fgb_in,
                    rnecro_roots=rnecro_r[a:b], rdur_roots=rdur_chunk,
                    nspell=nspell_c, ndur=ndur_c, detach=detach_body,
                )
            with L._fp32():
                energy_l2 = float(L.ENERGY_TARGET.get("l2", 0.0))
                if kind == "boltz_ver_neg":
                    is_neg_np = np.empty(len(rows_cpu), dtype=np.float32)
                    lo = 0
                    for cnt_k, nv_k in zip(counts[a:b], nvers[a:b]):
                        is_neg_np[lo : lo + nv_k] = 0.0
                        is_neg_np[lo + nv_k : lo + cnt_k] = 1.0
                        lo += cnt_k
                    is_neg_dev = torch.from_numpy(is_neg_np).to(dev, non_blocking=True)
                    q_sub = es.q[rows_dev].float() - 0.01 * is_neg_dev
                    lp = L.group_log_softmax(e, grp_dev, b - a)
                    tgt = torch.exp(L.group_log_softmax(q_sub / L.ENERGY_TARGET["tau"], grp_dev, b - a))
                    c_ce = -(tgt * lp).sum() / ng
                    if energy_l2 > 0.0:
                        e_all = e.float()
                        l2_sum = e_all.new_tensor(0.0)
                        lo = 0
                        for cnt_k, nv_k in zip(counts[a:b], nvers[a:b]):
                            l2_sum = l2_sum + e_all[lo : lo + nv_k].pow(2).mean()
                            lo += cnt_k
                        c_ce = c_ce + (energy_l2 * l2_sum) / ng
                    c_hf = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / ng
                elif kind == "pairwise_ver":
                    pair_rel = bool(L.ENERGY_TARGET.get("pair_rel", False))
                    wf_weight = float(L.ENERGY_TARGET.get("within_fate_weight", 0.0))
                    wf_dq = float(L.ENERGY_TARGET.get("within_fate_dq", 0.006))
                    wf_min_visits = int(L.ENERGY_TARGET.get("within_fate_min_visits", 0))
                    energy_var_l2 = float(L.ENERGY_TARGET.get("var_l2", 0.0))
                    q_all = es.q[rows_dev].float()
                    e_all = e.float()
                    vis_all = es.visits[rows_dev].float() if (pair_rel or v0_w > 0.0 or (wf_weight > 0.0 and wf_min_visits > 0)) else None
                    sv_all = es.sv[rows_dev].float() if v0_w > 0.0 else None
                    tau2_all = (0.032 / (vis_all - 1.0).clamp(min=1.0).pow(0.53)) if pair_rel else None
                    c_ce = L._pairwise_ver_chunk_loss(
                        e_all, q_all, counts[a:b], nvers[a:b], nbads[a:b], ng,
                        pair_rel=pair_rel, tau2_all=tau2_all,
                        wf_weight=wf_weight, wf_dq=wf_dq, wf_min_visits=wf_min_visits,
                        nflags=nflags_c if wf_weight > 0.0 else None,
                        energy_l2=energy_l2, energy_var_l2=energy_var_l2,
                        v0_w=v0_w, v0_tau=v0_tau, vis_all=vis_all, sv_all=sv_all,
                        grp_dev=grp_dev,
                    )
                    c_hf = e_all.new_zeros(())
                else:
                    lp = L.group_log_softmax(e, grp_dev, b - a)
                    tgt = L.energy_targets(es, rows_dev, grp_dev, b - a)
                    c_ce = -(tgt * lp).sum() / ng
                    c_hf = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / ng

            if backward_scale is not None and c_ce.requires_grad:
                scaled = c_ce * float(backward_scale)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                if h_grad is not None and h_in.grad is not None:
                    h_grad[a:b] = h_in.grad
                    any_grad = True
                if ctx_grad is not None and ctx_in.grad is not None:
                    ctx_grad[a:b] = ctx_in.grad
                    any_grad = True
                if fgb_grad is not None and fgb_in.grad is not None:
                    fgb_grad[a:b] = fgb_in.grad
                    any_grad = True
                ce = ce + c_ce.detach()
                hf = hf + c_hf.detach()
            else:
                ce = ce + c_ce
                hf = hf + c_hf

        if any_grad:
            bwd_tensors, bwd_grads = [], []
            if h_grad is not None:
                bwd_tensors.append(h)
                bwd_grads.append(h_grad)
            if ctx_grad is not None:
                bwd_tensors.append(rt0_ctx_r)
                bwd_grads.append(ctx_grad)
            if fgb_grad is not None:
                bwd_tensors.append(fgb_r)
                bwd_grads.append(fgb_grad)
            if bwd_tensors:
                torch.autograd.backward(bwd_tensors, bwd_grads)
        return ce, hf
    finally:
        for m, tr_m in zip(body_mods, body_modes):
            m.training = tr_m


def run_split_global_rl_train(
    t0_net,
    trunk,
    t2,
    gen_bundle,
    data_dirs,
    out_dir,
    dev,
    args,
    amp_ctx,
    scaler,
    amp_mode="none",
    use_amp=False,
    t2_stage_weights=None,
    t2_stage_tau=None,
    use_ow_ramp=False,
    train_generaling=False,
    t0_path="",
    hex_planes=False,
    t1_rich_head=False,
    pos_tf=0,
    vhead_res=False,
    kid_move_gather=False,
    kid_adv=False,
    energy_arch="conv3x3_pool",
    fresh_ehead=False,
    _sl=None,
):
    """Full `--t1-split-global` RL self-play trainer (with optional joint `--generaling` Engine 1+2
    training in the SAME invocation). Never falls through to legacy training!"""
    # Hard error on any legacy-only flag not honored by the Split-Global RL path (#134(b))
    unsupported = []
    if bool(getattr(args, "t1_trunk", False)):
        unsupported.append("--t1-trunk")
    if bool(getattr(args, "t1_int8", False)):
        unsupported.append("--t1-int8")
    if bool(getattr(args, "distill_t1", "")):
        unsupported.append("--distill-t1")
    if bool(getattr(args, "teacher", None)):
        unsupported.append("--teacher")
    if float(getattr(args, "t2h_prior_q", 0.0)) > 0.0:
        unsupported.append("--t2h-prior-q")
    if abs(float(getattr(args, "t2h_prior_temp", 1.0)) - 1.0) > 1e-6:
        unsupported.append("--t2h-prior-temp")
    if bool(getattr(args, "bn_recal_sub", "")):
        unsupported.append("--bn-recal-sub")
    if unsupported:
        raise ValueError(
            f"Unsupported legacy flag(s) under --t1-split-global RL training: {', '.join(unsupported)}"
        )

    t0_wall = time.time()
    assert_no_batchnorm(gen_bundle, "GeneralingBundle")
    if getattr(args, "value_loss", None) is not None:
        L.VALUE_LOSS = args.value_loss
    if getattr(args, "mse_scale", None) is not None:
        L.MSE_SCALE = float(args.mse_scale)
    if getattr(args, "sh4_clamp", None) is not None:
        L.SH4_CLAMP = float(args.sh4_clamp)
    et_updates = {}
    for attr, key in (
        ("energy_target", "kind"),
        ("energy_tau", "tau"),
        ("energy_strat_top", "strat_top"),
        ("energy_pair_rel", "pair_rel"),
        ("energy_l2", "l2"),
        ("energy_var_l2", "var_l2"),
        ("energy_within_fate_weight", "within_fate_weight"),
        ("energy_within_fate_dq", "within_fate_dq"),
        ("energy_wf_min_visits", "within_fate_min_visits"),
        ("energy_v0_distill_weight", "v0_distill_weight"),
        ("energy_v0_tau", "v0_tau"),
    ):
        if hasattr(args, attr):
            et_updates[key] = getattr(args, attr)
    if et_updates:
        L.ENERGY_TARGET.update(et_updates)
    L.ENERGY_TARGET["rng"] = np.random.default_rng(int(args.seed) + 1337)
    raw_gevl2_cfg = getattr(args, "gen_e_var_l2", None)
    gen_e_var_l2 = float(raw_gevl2_cfg) if raw_gevl2_cfg is not None else (float(args.energy_var_l2) if float(args.energy_var_l2) > 0.0 else 5e-3)
    if gen_e_var_l2 < 0.0 or not math.isfinite(gen_e_var_l2):
        raise ValueError(f"--gen-e-var-l2 must be finite and >= 0, got {gen_e_var_l2}")
    gen_v_scale = float(getattr(args, "gen_v_scale", 2.5))
    gen_e_weight = float(getattr(args, "gen_e_weight", 0.15))
    gen_e_dq_margin = float(getattr(args, "gen_e_dq_margin", 0.01))
    gen_tw_weight = float(getattr(args, "gen_tw_weight", 0.0))
    gen_outcome_weight = float(getattr(args, "gen_outcome_weight", 0.5))
    techline_board_grad_scale = float(getattr(args, "techline_board_grad_scale", 0.0))
    mlbd_weight = float(getattr(args, "mlbd_weight", 1.0))
    for _fn, _fv in (
        ("--gen-v-scale", gen_v_scale),
        ("--gen-e-weight", gen_e_weight),
        ("--gen-e-dq-margin", gen_e_dq_margin),
        ("--gen-tw-weight", gen_tw_weight),
        ("--gen-outcome-weight", gen_outcome_weight),
        ("--techline-board-grad-scale", techline_board_grad_scale),
        ("--mlbd-weight", mlbd_weight),
    ):
        if _fv < 0.0 or not math.isfinite(_fv):
            raise ValueError(f"{_fn} must be finite and >= 0, got {_fv}")
    print(
        f"split-global RL config: preset={getattr(args, 'preset', 's-era')} "
        f"energy=({L.ENERGY_TARGET['kind']}, w={args.energy_weight}, tau={L.ENERGY_TARGET['tau']}, "
        f"min_gv={args.energy_min_group_visits}, batch={args.energy_batch}, chunk={args.energy_chunk_kids}, "
        f"strat_top={L.ENERGY_TARGET.get('strat_top', 0)}, pair_rel={L.ENERGY_TARGET.get('pair_rel', False)}, "
        f"var_l2={L.ENERGY_TARGET.get('var_l2', 0.0)}, gen_e_var_l2={gen_e_var_l2}, wf=({L.ENERGY_TARGET.get('within_fate_weight', 0.0)},"
        f"dq={L.ENERGY_TARGET.get('within_fate_dq', 0.006)},mv={L.ENERGY_TARGET.get('within_fate_min_visits', 0)}), "
        f"detach={bool(args.energy_detach)}, max_gens={args.energy_max_gens}) "
        f"gen=(v_scale={gen_v_scale}, e_w={gen_e_weight}, dq_margin={gen_e_dq_margin}, "
        f"tw_w={gen_tw_weight}, oc_w={gen_outcome_weight}, tc_grad={techline_board_grad_scale}, mlbd_w={mlbd_weight}) "
        f"t1=(ow={args.outcome_weight}, disc={bool(args.outcome_discount)}, vn0={args.t1_visit_n0}, "
        f"int_mv={args.t1_int_min_visits}, node={bool(args.t1_node)}) "
        f"t2=(prn={bool(args.t2_per_record_norm)}, sw={list(t2_stage_weights) if t2_stage_weights is not None else None}) "
        f"opt=(lr={args.lr}, batch={args.batch}/{args.t1_batch}, swa={args.swa_start}, "
        f"nd1d={bool(args.adam_no_decay_1d)}, warm={args.opt_warm_schedule}, vloss={L.VALUE_LOSS}, "
        f"freeze_bn={bool(args.freeze_bn)}, freeze_trunk={bool(args.freeze_trunk)}, "
        f"trunk_lr_scale={getattr(args, 'trunk_lr_scale', None)}, hash_ho={bool(args.hash_holdout)}, ho_emax={args.holdout_energy_max})",
        flush=True,
    )
    net1 = trunk.net
    t0_net = t0_net.to(dev)
    trunk = trunk.to(dev)
    t2 = t2.to(dev)
    gen_bundle = gen_bundle.to(dev)
    adapter = SplitGlobalT2Adapter(t2)
    pos_value = not bool(args.t1_node)
    ns = int(t2.n_scalars)
    ls = int(t2.lv_slots)
    d_unit = int(t2.d_unit)
    world_rspell_channels = int(getattr(t2, "world_rspell_channels", L.SPELL_CHANNELS))
    req_kp2 = getattr(args, "k_pack_v2", None)
    k_pack_v2 = bool(req_kp2) if req_kp2 is not None else (ls >= L.LV_SLOTS_SPELLS_K108)
    bn_crc_before = L._bn_stats_crc(net1, t2, t0_net, gen_bundle)

    if args.average:
        with torch.no_grad():
            for m, fn in ((t0_net, "t0.pt"), (net1, "net.pt"), (t2, "t2.pt"), (gen_bundle, "gen.pt")):
                sds = [
                    torch.load(os.path.join(d, fn), map_location=dev, weights_only=False)
                    for d in args.average
                    if os.path.exists(os.path.join(d, fn))
                ]
                if not sds:
                    continue
                cur = m.state_dict()
                avg = {}
                for k, v in cur.items():
                    src = [x for x in sds if k in x and x[k].shape == v.shape]
                    if not src:
                        avg[k] = v
                    elif v.dtype.is_floating_point:
                        avg[k] = torch.stack([x[k].float() for x in src]).mean(0).to(v.dtype)
                    else:
                        avg[k] = src[0][k]
                m.load_state_dict(avg)
        print(f"averaged {len(args.average)} split-global nets: {' '.join(args.average)}", flush=True)
        args.epochs = 0

    # --- 1. Load board RL data (`t1/`, `t2/`, `t1e/`) ---
    bank = L.RosterBank(d_unit=d_unit)
    recs, kids, t2_rids = L.load_t2_arb(
        data_dirs, bank, sub=args.t2_sub, min_turns=args.t2h_min_turns, drop_t2h_kids=args.t2h_drop_kids,
        n_scalars=ns,
    )
    harvested = (
        torch.from_numpy(L.LOAD_T2_HARVESTED.copy())
        if len(L.LOAD_T2_HARVESTED) == len(recs)
        else torch.zeros(len(recs), dtype=torch.bool)
    )
    is_t2_sub = L.LOAD_T2_IS_T2.copy() if len(L.LOAD_T2_IS_T2) == len(recs) else np.zeros(len(recs), dtype=bool)
    nk_ = recs["kids"].astype(np.int64)
    if len(recs):
        nz = kids["n"] > 0
        cs = np.empty(len(nz) + 1, dtype=np.int64)
        cs[0] = 0
        np.cumsum(nz, out=cs[1:])
        end = np.cumsum(nk_)
        has_prior = (cs[end] - cs[end - nk_]) > 0
    else:
        has_prior = np.zeros(0, bool)
    prior_share = float(has_prior.mean()) if len(recs) else 0.0
    print(f"tier-2 (split-global) records with prior targets: {has_prior.sum()} of {len(recs)} ({prior_share:.1%})")
    if len(recs) > 0 and prior_share < args.min_prior_share and not args.energy_only and not args.average:
        sys.exit(f"only {prior_share:.2%} of tier-2 records have prior targets (< --min-prior-share {args.min_prior_share})")

    t2_gctx = read_gctx_for_chunks(data_dirs, args.t2_sub, expected_n=len(recs)) if len(recs) else None

    r1, t1_rids, _ = L.load_t1_arb(
        data_dirs, bank, n_scalars=ns, int_min_visits=0, world_rspell_channels=world_rspell_channels
    )
    t1_gctx = read_gctx_for_chunks(data_dirs, "t1", expected_n=len(r1)) if len(r1) else None
    if args.t1_int_min_visits > 0 and len(r1):
        n_before_i1 = len(r1)
        keep_int1 = ((r1["outcome"] & 3) != 0) | (r1["visits"] >= args.t1_int_min_visits)
        r1 = r1[keep_int1]
        t1_rids = t1_rids[keep_int1]
        if t1_gctx is not None:
            t1_gctx = t1_gctx.subset(keep_int1)
        print(f"t1_int_min_visits={args.t1_int_min_visits}: kept {len(r1)}/{n_before_i1} T1 records (dropped {n_before_i1 - len(r1)} shallow outcome==0 interior records)")
    if len(r1):
        keep1 = np.isin(r1["stage"], (0, 3))
        # Purge historical unsearched `l.terminal` necro-kill pass-loop stubs (`stage == 0`,
        # `visits <= 25`, `target == prior >= 0.75`) emitted before the Stage-2 necro-kill fix.
        term_stub = (
            (r1["stage"] == 0)
            & (r1["visits"] <= 25)
            & (r1["target"] >= 0.75)
            & (np.abs(r1["target"].astype(np.float32) - r1["prior"].astype(np.float32)) < 1e-4)
        )
        n_stub = int((keep1 & term_stub).sum())
        if n_stub > 0 and int((keep1 & (~term_stub)).sum()) > 0:
            keep1 = keep1 & (~term_stub)
            print(f"t1_terminal_stub_filter: dropped {n_stub} unsearched vis<=25 terminal stubs", flush=True)
        r1 = r1[keep1]
        t1_rids = t1_rids[keep1]
        if t1_gctx is not None:
            t1_gctx = t1_gctx.subset(keep1)
    e_dirs, _ = L.select_energy_dirs(data_dirs, args.energy_max_gens)
    es, _, keep_e_g = L.ArbESet.from_dirs(
        e_dirs, bank, dev, min_visits=args.energy_min_group_visits, n_scalars=ns,
        world_rspell_channels=world_rspell_channels,
    )
    e_gctx_raw = read_gctx_for_chunks(e_dirs, "t1e", expected_n=len(keep_e_g)) if len(keep_e_g) else None
    e_gctx = e_gctx_raw.subset(keep_e_g) if e_gctx_raw is not None else None
    if e_gctx is not None:
        assert len(e_gctx) == es.n, (len(e_gctx), es.n)
    gctx_enabled = bool(t1_gctx is not None or t2_gctx is not None or e_gctx is not None)
    if gctx_enabled:
        print(
            f"MLGC v1 .gctx sidecars loaded: t1={len(t1_gctx) if t1_gctx is not None else 0}, "
            f"t2={len(t2_gctx) if t2_gctx is not None else 0}, "
            f"t1e={len(e_gctx) if e_gctx is not None else 0} (live techline_enc recomputation)",
            flush=True,
        )
    bank.to_device(dev)
    roster_crcs = bank.crc_numpy()

    ds = L.ArbT2Set(recs, kids, t2_rids, bank, dev, args.all_visit_targets, lv_slots=ls, is_t2=is_t2_sub, sub=args.t2_sub) if len(recs) else None
    if ds is not None:
        ds.min_support = args.min_cell_support
        ds.per_record_norm = args.t2_per_record_norm
        ds.stage_weights = t2_stage_weights
        ds.stage_tau = t2_stage_tau

    xs1 = L.ArbT1Set(r1, t1_rids, bank, dev) if len(r1) else None
    ys1 = torch.from_numpy(r1["target"].astype(np.float32)).to(dev) if len(r1) else torch.empty(0, device=dev)
    stage1 = xs1.stage if xs1 is not None else None
    if _sl is None:
        import minions_steps_learner as _sl
    t1_caps = L.infer_t1_turn_cap(r1, gctx=t1_gctx) if len(r1) else np.zeros(0, dtype=np.int32)
    out1_np, has_out1_np = L.outcome_value_discounted(r1, turn_cap=t1_caps) if args.outcome_discount else _sl.outcome_value(r1)
    has_out1 = torch.from_numpy(has_out1_np).to(dev)
    out1 = torch.from_numpy(out1_np).to(dev)
    vis1 = torch.from_numpy(r1["visits"].astype(np.float32)).to(dev) if len(r1) else torch.empty(0, device=dev)
    turn1 = torch.from_numpy(r1["turn"].astype(np.float32)).to(dev) if len(r1) else torch.empty(0, device=dev)
    ow_active = (args.outcome_weight_min > 0.0 or args.outcome_weight_max > 0.0) if use_ow_ramp else (args.outcome_weight > 0.0)
    is_fast_out = (vis1 == 0) & has_out1
    has_fast_vis = bool((vis1 == 0).any().item()) if len(vis1) else False

    if ds is not None and ds.n > 0:
        all_idx = torch.arange(ds.n, device=dev)
        if args.hash_holdout:
            ho_mask = torch.from_numpy(
                L.arb_board_state_holdout_mask(t2_rids, recs["rboard"], recs["rterr"], recs["rreinf"], recs["rscal"], args.holdout_every, roster_crcs)
            ).to(dev)
        else:
            ho_mask = (all_idx % args.holdout_every) == 0
        ho, tr = all_idx[ho_mask], all_idx[~ho_mask]
        hv = harvested.to(dev)
        tr_h, tr_o = tr[hv[tr]], tr[~hv[tr]]
    else:
        ho = tr = tr_h = tr_o = torch.empty(0, dtype=torch.long, device=dev)

    def t2_batch():
        bs = min(int(args.batch), max(len(tr), 1))
        if args.t2h_share > 0 and len(tr_h) and len(tr_o):
            nh = int(round(bs * args.t2h_share))
            return torch.cat([tr_h[torch.randint(len(tr_h), (nh,), device=dev)], tr_o[torch.randint(len(tr_o), (bs - nh,), device=dev)]])
        return tr[torch.randint(len(tr), (bs,), device=dev)]

    if len(r1) > 0:
        i1 = torch.arange(len(r1), device=dev)
        if args.hash_holdout:
            ho1_mask = torch.from_numpy(
                L.arb_board_state_holdout_mask(t1_rids, r1["rboard"], r1["rterr"], r1["rreinf"], r1["rscal"], args.holdout_every, roster_crcs)
            ).to(dev)
        else:
            ho1_mask = (i1 % args.holdout_every) == 0
        ho1, tr1 = i1[ho1_mask], i1[~ho1_mask]
        if has_fast_vis:
            min_v = max(args.t1_min_visits, 1)
            tr1 = tr1[(vis1[tr1] >= min_v) | (is_fast_out[tr1] if ow_active else False)]
        elif args.t1_min_visits:
            tr1 = tr1[vis1[tr1] >= args.t1_min_visits]
        ho1_search = ho1[vis1[ho1] > 0] if has_fast_vis else ho1
    else:
        ho1 = tr1 = ho1_search = torch.empty(0, dtype=torch.long, device=dev)

    eg_cpu = torch.arange(es.n, dtype=torch.int64)
    if args.hash_holdout and es.n > 0:
        er_ids, er_b, er_t, er_r, er_s = es.root_board_state_cpu()
        hoe_mask_cpu = torch.from_numpy(L.arb_board_state_holdout_mask(er_ids, er_b, er_t, er_r, er_s, args.holdout_every, roster_crcs))
        hoe_cpu, tre_cpu = eg_cpu[hoe_mask_cpu], eg_cpu[~hoe_mask_cpu]
    else:
        hoe_cpu, tre_cpu = eg_cpu[eg_cpu % args.holdout_every == 0], eg_cpu[eg_cpu % args.holdout_every != 0]

    # --- 2. Load joint Generaling chunks (`MLG1`, `MLG2`, `MLBD`) when `--generaling` is enabled ---
    r_g1 = np.zeros(0, dtype=MLG1_DTYPE)
    r_g1_oc = np.zeros(0, dtype=np.float32)
    r_g2 = np.zeros(0, dtype=MLG2_DTYPE)
    r_bd = np.zeros(0, dtype=MLBD_DTYPE)
    tr_g1_idx = ho_g1_idx = np.zeros(0, dtype=np.int64)
    g2_groups_tr, g2_groups_ho = [], []
    tr_bd_idx = ho_bd_idx = np.zeros(0, dtype=np.int64)
    gen_files_info = {"mlg1_files": 0, "mlg2_files": 0, "mlbd_files": 0}
    if train_generaling:
        r_g1, n_f1, r_g2, n_f2, g2_groups_all = read_gen_t1_t2_paired(data_dirs)
        r_g1_oc = (
            mlg1_outcome_value_discounted(r_g1)
            if args.outcome_discount
            else r_g1["outcome"].astype(np.float32)
        )
        # When `mlbd_weight == 0.0`, only load the newest data dir for MLBD integrity telemetry
        # (`over_budget_mlbd_pos`, `mlbd_regime1_pos`) instead of reading millions of unused rows.
        bd_dirs = data_dirs if mlbd_weight > 0.0 else (data_dirs[-1:] if data_dirs else [])
        r_bd, n_fb = read_gen_chunks(bd_dirs, "board_ebm", MLBD_MAGIC, MLBD_DTYPE)
        gen_files_info = {"mlg1_files": n_f1, "mlg2_files": n_f2, "mlbd_files": n_fb}
        g_t1_min_v = int(args.t1_min_visits) if int(args.t1_min_visits) > 0 else 1
        ho_g1 = game_id_holdout_mask(r_g1["game_id"], args.holdout_every) if len(r_g1) else np.zeros(0, dtype=bool)
        tr_g1_idx = np.flatnonzero((~ho_g1) & (r_g1["visits"] >= g_t1_min_v)) if len(r_g1) else np.zeros(0, dtype=np.int64)
        ho_g1_idx = np.flatnonzero(ho_g1 & (r_g1["visits"] >= g_t1_min_v)) if len(r_g1) else np.zeros(0, dtype=np.int64)
        if g2_groups_all:
            ho_g2 = game_id_holdout_mask(r_g2["game_id"], args.holdout_every)
            for r_idx, idx_g in g2_groups_all:
                if bool(ho_g2[idx_g[0]]):
                    g2_groups_ho.append((r_idx, idx_g))
                else:
                    g2_groups_tr.append((r_idx, idx_g))
        ho_bd = game_id_holdout_mask(r_bd["game_id"], args.holdout_every) if len(r_bd) else np.zeros(0, dtype=bool)
        tr_bd_idx = np.flatnonzero(~ho_bd) if (mlbd_weight > 0.0 and len(r_bd)) else np.zeros(0, dtype=np.int64)
        ho_bd_idx = np.flatnonzero(ho_bd) if (mlbd_weight > 0.0 and len(r_bd)) else np.zeros(0, dtype=np.int64)
        print(
            f"generaling joint data: mlg1={len(tr_g1_idx)}/{len(ho_g1_idx)} (tr/ho), "
            f"mlg2_groups={len(g2_groups_tr)}/{len(g2_groups_ho)}, mlbd={len(tr_bd_idx)}/{len(ho_bd_idx)}",
            flush=True,
        )

    # Pre-pack `g2_groups_tr` into flat contiguous CSR arrays for fast per-step batch gathering.
    if g2_groups_tr:
        g2_tr_root_ids = np.array([x[0] for x in g2_groups_tr], dtype=np.int64)
        g2_tr_lens = np.array([len(x[1]) for x in g2_groups_tr], dtype=np.int64)
        g2_tr_starts = np.empty_like(g2_tr_lens)
        g2_tr_starts[0] = 0
        if len(g2_tr_lens) > 1:
            np.cumsum(g2_tr_lens[:-1], out=g2_tr_starts[1:])
        g2_tr_order = np.concatenate([x[1] for x in g2_groups_tr], axis=0)
        g2_tr_cd = np.ascontiguousarray(r_g2["cand_delta"][g2_tr_order], dtype=np.float32)
        g2_tr_q = np.ascontiguousarray(r_g2["multi_ply_q"][g2_tr_order], dtype=np.float32)
        g2_tr_v = np.ascontiguousarray(r_g2["visits"][g2_tr_order], dtype=np.float32)
        del g2_tr_order
    else:
        g2_tr_root_ids = np.zeros(0, dtype=np.int64)
        g2_tr_starts = np.zeros(0, dtype=np.int64)
        g2_tr_lens = np.zeros(0, dtype=np.int64)
        g2_tr_cd = np.zeros((0, CAND_DELTA_DIM), dtype=np.float32)
        g2_tr_q = np.zeros(0, dtype=np.float32)
        g2_tr_v = np.zeros(0, dtype=np.float32)

    has_gen_data = bool(len(tr_g1_idx) or len(g2_groups_tr) or len(tr_bd_idx))
    gen_wf_min_v = int(args.energy_wf_min_visits) if int(args.energy_wf_min_visits) > 0 else 4
    rng_np = np.random.default_rng(int(args.seed) + 1337)

    # --- 3. Holdout evaluation (Split-Global board + Generaling Engine 1/2) ---
    def _val_metrics_sum(logit, y):
        logit, y = logit.float(), y.float()
        bce = F.binary_cross_entropy_with_logits(logit, y, reduction="sum")
        yc = y.clamp(1e-6, 1 - 1e-6)
        ent = -(yc * yc.log() + (1 - yc) * (1 - yc).log()).sum()
        mse = (torch.sigmoid(logit) - y).pow(2).sum()
        return bce.item(), (bce - ent).item(), mse.item()

    def _compute_gen_telemetry(r_g1_t, r_bd_t):
        """Compute Turn-0 calibration (`p0_win`, `p0_sq`, `p0_v_g1_bias`) & MLBD integrity
        (`over_budget_mlbd_pos`, `mlbd_regime1_pos`) telemetry on `r_g1_t` / `r_bd_t`."""
        tel = {}
        if len(r_bd_t) > 0:
            pos_bd = r_bd_t["is_pos"] > 0
            tel["over_budget_mlbd_pos"] = int(
                np.sum(pos_bd & (r_bd_t["m_b_adj"].astype(np.int64) > r_bd_t["m_eff_rem"].astype(np.int64)))
            )
            tel["mlbd_regime1_pos"] = int(np.sum(pos_bd & (r_bd_t["regime_c"] == 1)))
        if len(r_g1_t) > 0:
            oc_raw = r_g1_t["outcome"].astype(np.float32)
            known_oc = np.isfinite(oc_raw) & (oc_raw >= 0.0)
            t0_m = (r_g1_t["turn"] == 0) & (r_g1_t["gen_scal"][:, 17] > 0.5) & known_oc
            if not bool(t0_m.any()):
                t0_m = (r_g1_t["turn"] == 0) & known_oc
            if bool(t0_m.any()):
                t0_idx = np.flatnonzero(t0_m)
                if len(t0_idx) > 2048:
                    t0_idx = t0_idx[np.linspace(0, len(t0_idx) - 1, 2048).round().astype(np.int64)]
                sub_t0 = r_g1_t[t0_idx]
                oc_t0 = sub_t0["outcome"].astype(np.float32)
                sq_t0 = sub_t0["search_q"].astype(np.float32)
                tel["p0_n"] = int(len(sub_t0))
                tel["p0_win"] = float(oc_t0.mean())
                tel["p0_sq"] = float(sq_t0.mean())
                tel["p0_bid_mean"] = float((sub_t0["gen_scal"][:, 1].astype(np.float32) * 10.0).mean())
                was_tr = gen_bundle.training
                gen_bundle.eval()
                try:
                    with torch.no_grad(), L._fp32():
                        v_preds = []
                        for i0 in range(0, len(sub_t0), 512):
                            sl = sub_t0[i0 : i0 + 512]
                            ts_ = torch.from_numpy(np.ascontiguousarray(sl["tech_slots"])).to(dev)
                            gs_ = torch.from_numpy(np.ascontiguousarray(sl["gen_scal"])).to(dev)
                            bm_ = torch.from_numpy(np.ascontiguousarray(sl["board_mask"])).to(dev)
                            ph_ = torch.from_numpy(np.ascontiguousarray(sl["pool_h128"])).to(dev)
                            hb_ = torch.from_numpy(np.ascontiguousarray(sl["hand_b"])).to(dev)
                            tctx_ = gen_bundle.techline_enc(ts_, gs_)
                            zb_ = gen_bundle.board_sum(
                                ph_.reshape(-1, 256), hb_.reshape(-1, L.SPELL_CHANNELS, L.NUM_SPELLS)
                            ).reshape(-1, B_MAX, D_EMB)
                            zu_ = gen_bundle.board_agg(zb_, bm_)
                            _, vg1_ = gen_bundle.gen_t1(tctx_, zu_, gs_)
                            v_preds.append(vg1_.float().cpu().numpy())
                        v_all = np.concatenate(v_preds, axis=0)
                        tel["p0_v_g1_bias"] = float((v_all - oc_t0).mean())
                finally:
                    gen_bundle.train(was_tr)
        return tel

    def holdout(
        ds=ds, ho=ho,
        xs1=xs1, ys1=ys1, vis1=vis1, out1=out1, has_out1=has_out1, stage1=stage1,
        has_fast_vis=has_fast_vis, ho1=ho1, ho1_search=ho1_search,
        es=es, hoe_cpu=hoe_cpu, include_gen=True,
        r_g1_h=r_g1, ho_g1_idx_h=ho_g1_idx, r_g2_h=r_g2, g2_groups_ho_h=g2_groups_ho,
        r_bd_h=r_bd, ho_bd_idx_h=ho_bd_idx,
        t2_gctx_h=t2_gctx, t1_gctx_h=t1_gctx, e_gctx_h=e_gctx,
    ):
        mods_ = list(t0_net.modules()) + list(trunk.modules()) + list(t2.modules()) + list(gen_bundle.modules())
        modes = [m.training for m in mods_]
        t0_net.eval()
        trunk.eval()
        t2.eval()
        gen_bundle.eval()
        ex = {}
        if torch.device(dev).type == "cuda":
            torch.cuda.empty_cache()
        try:
            with torch.no_grad(), L._fp32():
                prior_sum = h_sum = 0.0
                n_rec = 0
                val_bce = val_exc = val_mse = 0.0
                val_mse_rec_sum = 0.0
                n_val_rec = 0
                node_bce = node_exc = node_mse = 0.0
                n_val = n_node = 0
                if ds is not None and len(ho):
                    has_sp_ds = bool(getattr(ds, "has_spells", False))
                    for i in range(0, len(ho), 512):
                        b = ho[i : i + 512]
                        nb = len(b)
                        with amp_ctx():
                            t0_ctx, t0_slot, rtbl, rnecro = ds.bank.eval_t0(t0_net, ds.rids[b])
                            rb = ds.rboard[b].to(torch.int32)
                            rt = ds.rterr[b].to(torch.int32)
                            rr = ds.rreinf[b].float()
                            rs = ds.rscal[b]
                            rs_c = canonicalize_rscal_global(rs, strip_money_from_nw=True)
                            rdr_b = ds.rdur[b] if has_sp_ds else None
                            nsp_b = ds.nspell[b] if has_sp_ds else None
                            ndr_b = ds.ndur[b] if has_sp_ds else None
                            h, base_p, _ = trunk.forward_trunk_with_base(rb, rt, rs_c, rr, rtbl, t0_ctx, rnecro=rnecro, rdur=rdr_b)
                            gscal = extract_global_scal(rs)
                            z0 = torch.zeros(nb, D_EMB, device=dev, dtype=gscal.dtype)
                            tctx = _resolve_tctx(t2_gctx_h, gen_bundle.techline_enc, b, dev, gscal.dtype)
                            fgb = gen_bundle.post_film(gscal, z0, tctx)
                            hidx = torch.arange(nb, device=dev, dtype=torch.int32)
                            logit, vlog, v, _ = adapter.forward_t2_dense(
                                h, base_p, t0_ctx, t0_slot, rtbl, hidx,
                                ds.nfinal[b].to(torch.int32), ds.nflags[b].to(torch.int32),
                                ds.nreinf[b].float(), ds.nscal[b], fgb,
                                rnecro=rnecro, rdur=rdr_b, ndur=ndr_b, nspell=nsp_b, need_ehead=False,
                            )
                        rec_of, kid = ds.batch(b)
                        flat = ds.kflat[kid].long()
                        lg = logit[rec_of, flat].float()
                        vl = vlog[rec_of, flat].float()
                        if getattr(ds, "has_kdst", False):
                            lg, vl = adapter.t2.add_explicit_move_gather(
                                adapter.t2.last_y, rec_of, ds.ksrc[kid], ds.kslot[kid], ds.kdst[kid], lg, vl
                            )
                        adapter.t2.last_y = None
                        v = v.float()
                        group_cell = torch.where(L.is_joint_stage_tensor(ds.stage_t[b][rec_of]), 0, ds.kcell[kid].long())
                        group = rec_of * CELLS + group_cell
                        ng = nb * CELLS
                        lp = L.group_log_softmax(lg, group, ng)
                        kn = ds.kn[kid]
                        tot = torch.zeros(ng, device=lg.device).index_add_(0, group, kn)
                        tgt = kn / tot[group].clamp(min=1e-9)
                        supp = torch.zeros(ng, device=lg.device).index_add_(0, group, (kn > 0).float())
                        cell_ok = (tot > 0) & (supp >= getattr(ds, "min_support", 1))
                        tgt = tgt * cell_ok[group]
                        n_cells = cell_ok.sum().clamp(min=1)
                        prior_sum += (-(tgt * lp).sum() / n_cells).item() * nb
                        h_sum += (-(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / n_cells).item() * nb
                        n_rec += nb
                        km, qm = ds.kqok[kid], ds.qok[b]
                        kq = ds.kq[kid]
                        nk = int(km.sum().item())
                        nq = int(qm.sum().item())
                        if nk > 0:
                            vb, ve, vm = _val_metrics_sum(vl[km], kq[km])
                            val_bce += vb
                            val_exc += ve
                            val_mse += vm
                            n_val += nk
                            per_kid_se = (torch.sigmoid(vl.float()) - kq.float()).pow(2) * km.float()
                            rec_kcnt = torch.zeros(nb, device=vl.device, dtype=torch.float32).index_add_(0, rec_of, km.float())
                            rec_ksum = torch.zeros(nb, device=vl.device, dtype=torch.float32).index_add_(0, rec_of, per_kid_se)
                            has_k = rec_kcnt > 0
                            if bool(has_k.any()):
                                val_mse_rec_sum += (rec_ksum[has_k] / rec_kcnt[has_k]).sum().item()
                                n_val_rec += int(has_k.sum().item())
                        if nq > 0:
                            nb_, ne_, nm_ = _val_metrics_sum(v[qm], ds.q[b][qm])
                            node_bce += nb_
                            node_exc += ne_
                            node_mse += nm_
                            n_node += nq
                        del h, base_p, logit, vlog, v, lg, vl, lp, tgt, t0_ctx, t0_slot, rtbl

                t1_bce = t1_exc = t1_mse = pv_bce = 0.0
                omse_sum = 0.0
                omse_cnt = 0
                if xs1 is not None and len(ho1):
                    for i in range(0, len(ho1), 512):
                        b = ho1[i : i + 512]
                        yb = ys1[b]
                        with amp_ctx():
                            rb, rt, rs, rr, rtbl, rt0_ctx, rnecro = xs1.batch_inputs(t0_net, b)
                            rsp1, rdr1 = xs1.batch_spell_inputs(b)
                            rs_c = canonicalize_rscal_global(rs, strip_money_from_nw=True)
                            h1, b28, rstat = trunk.forward_trunk_with_base(rb, rt, rs_c, rr, rtbl, rt0_ctx, rnecro=rnecro, rdur=rdr1)
                            gscal = extract_global_scal(rs)
                            z0 = torch.zeros(len(b), D_EMB, device=dev, dtype=gscal.dtype)
                            tctx = _resolve_tctx(t1_gctx_h, gen_bundle.techline_enc, b, dev, gscal.dtype)
                            fgb = gen_bundle.post_film(gscal, z0, tctx)
                            pidx = torch.arange(len(b), device=dev, dtype=torch.int32)
                            v_node, v_pos = adapter.forward_root_logits_both(
                                h1, b28, rstat, rs_c, rr, rt0_ctx, pidx, rsp1, gscal, fgb, rdur=rdr1
                            )
                            v1_l = v_node if args.t1_node else v_pos
                            pv_l = v_pos if args.t1_node else None
                        v1_l = v1_l.float()
                        sm = (vis1[b] > 0) if has_fast_vis else torch.ones(len(b), dtype=torch.bool, device=dev)
                        if bool(sm.any()):
                            tb, te, tm_ = _val_metrics_sum(v1_l[sm], yb[sm])
                            t1_bce += tb
                            t1_exc += te
                            t1_mse += tm_
                            if pv_l is not None:
                                pv_bce += F.binary_cross_entropy_with_logits(pv_l[sm].float(), yb[sm].float(), reduction="sum").item()
                        om = has_out1[b]
                        if bool(om.any()):
                            omse_sum += (torch.sigmoid(v1_l[om]) - out1[b][om].float()).pow(2).sum().item()
                            omse_cnt += int(om.sum().item())
                        del h1, b28, rstat, v_node, v_pos, v1_l, pv_l
                n_ho1 = len(ho1_search)
                y_ho = ys1[ho1_search].clamp(1e-6, 1 - 1e-6) if n_ho1 else torch.empty(0, device=dev)
                h1_ent = -(y_ho * y_ho.log() + (1 - y_ho) * (1 - y_ho).log()).mean().item() if n_ho1 else 0.0
                if omse_cnt > 0:
                    ex["t1_outcome_mse"] = omse_sum / omse_cnt

                if es is not None and hoe_cpu is not None and len(hoe_cpu):
                    hoe_eval = hoe_cpu
                    if args.holdout_energy_max > 0 and len(hoe_cpu) > args.holdout_energy_max:
                        sel = torch.linspace(0, len(hoe_cpu) - 1, steps=args.holdout_energy_max).round().long()
                        hoe_eval = hoe_cpu[sel]
                    ho_chunk_kids = max(args.energy_chunk_kids, 8192) if args.energy_chunk_kids else 0
                    ce_sum = hf_sum = 0.0
                    sh_np = np.zeros(7, dtype=np.float64)
                    for i in range(0, len(hoe_eval), 64):
                        gb_cpu = hoe_eval[i : i + 64]
                        _, rboard_r, rterr_r, rreinf_r, rscal_r = es.root_rows_dev(gb_cpu)
                        _, rdur_r = es.root_spell_rows_dev(gb_cpu)
                        rids_r_cpu = es.rids_cpu[es.root_cpu[gb_cpu]]
                        rscal_rc = canonicalize_rscal_global(rscal_r, strip_money_from_nw=True)
                        gscal_r = extract_global_scal(rscal_r)
                        z0_r = torch.zeros(len(gb_cpu), D_EMB, device=dev, dtype=gscal_r.dtype)
                        tctx_r = _resolve_tctx(e_gctx_h, gen_bundle.techline_enc, gb_cpu, dev, gscal_r.dtype)
                        with amp_ctx():
                            rt0_ctx_r, _, rtbl_r, rnecro_r = es.bank.eval_t0(t0_net, rids_r_cpu)
                            he, base_p_r, _ = trunk.forward_trunk_with_base(
                                rboard_r, rterr_r, rscal_rc, rreinf_r, rtbl_r, rt0_ctx_r,
                                rnecro=rnecro_r, rdur=rdur_r,
                            )
                            fgb_r = gen_bundle.post_film(gscal_r, z0_r, tctx_r)
                        cnt_cpu = es.nkids_cpu[gb_cpu]
                        ranges = L.energy_chunks(cnt_cpu, ho_chunk_kids) if ho_chunk_kids else [(0, len(gb_cpu))]
                        for a, b_ in ranges:
                            gc_cpu, cc_cpu = gb_cpu[a:b_], cnt_cpu[a:b_]
                            grp_cpu, rows_cpu = L._energy_chunk_rows_cpu(es, gc_cpu, cc_cpu)
                            if len(rows_cpu) == 0:
                                continue
                            grp_dev = grp_cpu.to(dev, non_blocking=True)
                            rows_dev = rows_cpu.to(dev, non_blocking=True)
                            nfinal_c, nflags_c, nreinf_c, nscal_c = es.child_rows_dev(rows_cpu)
                            nspell_c, ndur_c = es.child_spell_rows_dev(rows_cpu)
                            rdur_chunk = rdur_r[a:b_] if rdur_r is not None else None
                            with amp_ctx():
                                e = adapter.forward_energy_factored(
                                    he[a:b_], base_p_r[a:b_], rt0_ctx_r[a:b_], rtbl_r[a:b_], grp_dev,
                                    nfinal_c, nflags_c, nscal_c, nreinf_c, fgb_r[a:b_],
                                    rnecro_roots=rnecro_r[a:b_], rdur_roots=rdur_chunk, nspell=nspell_c, ndur=ndur_c,
                                )
                            e = e.float()
                            lp = L.group_log_softmax(e, grp_dev, b_ - a)
                            tgt = L.energy_targets(es, rows_dev, grp_dev, b_ - a)
                            ce_sum += (-(tgt * lp).sum()).item()
                            hf_sum += (-(tgt * torch.log(tgt.clamp(min=1e-9))).sum()).item()
                            L._accum_sharpness_chunk(e, torch.exp(lp), es.visits[rows_dev], es.sv[rows_dev], cc_cpu.tolist(), sh_np)
                    n_hoe = len(hoe_eval)
                    ex |= {"energy": ce_sum / n_hoe, "energy_excess": (ce_sum - hf_sum) / n_hoe}
                    ex |= {k: float(sh_np[j] / n_hoe) for j, k in enumerate(("e_p_top", "e_p_top10", "e_top1_agree", "e_p_one_visit", "e_sd", "e_p_topfam", "e_topfam_agree"))}

                if include_gen and (train_generaling or len(ho_g1_idx_h) > 0 or len(g2_groups_ho_h) > 0 or len(ho_bd_idx_h) > 0):
                    if len(ho_g1_idx_h) > 0:
                        n_g1_h = len(ho_g1_idx_h)
                        sel_g1_h = ho_g1_idx_h[np.linspace(0, n_g1_h - 1, min(1024, n_g1_h)).round().astype(np.int64)]
                        sub = r_g1_h[sel_g1_h]
                        ts = torch.from_numpy(np.ascontiguousarray(sub["tech_slots"])).to(dev)
                        gs = torch.from_numpy(np.ascontiguousarray(sub["gen_scal"])).to(dev)
                        bm = torch.from_numpy(np.ascontiguousarray(sub["board_mask"])).to(dev)
                        ph = torch.from_numpy(np.ascontiguousarray(sub["pool_h128"])).to(dev)
                        hb = torch.from_numpy(np.ascontiguousarray(sub["hand_b"])).to(dev)
                        sq = torch.from_numpy(np.ascontiguousarray(sub["search_q"])).to(dev)
                        tctx = gen_bundle.techline_enc(ts, gs)
                        zb = gen_bundle.board_sum(ph.reshape(-1, 256), hb.reshape(-1, L.SPELL_CHANNELS, L.NUM_SPELLS)).reshape(-1, B_MAX, D_EMB)
                        zu = gen_bundle.board_agg(zb, bm)
                        _, v_g1 = gen_bundle.gen_t1(tctx, zu, gs)
                        ex["gen_t1_mse"] = float((v_g1 - sq).pow(2).mean().item())
                    if len(g2_groups_ho_h) > 0:
                        n_g2_h = len(g2_groups_ho_h)
                        sel_g2_i = np.linspace(0, n_g2_h - 1, min(256, n_g2_h)).round().astype(np.int64)
                        sel_ho = [g2_groups_ho_h[int(i)] for i in sel_g2_i]
                        root_ids = [x[0] for x in sel_ho]
                        sub_r = r_g1_h[root_ids]
                        ts_r = torch.from_numpy(np.ascontiguousarray(sub_r["tech_slots"])).to(dev)
                        gs_r = torch.from_numpy(np.ascontiguousarray(sub_r["gen_scal"])).to(dev)
                        bm_r = torch.from_numpy(np.ascontiguousarray(sub_r["board_mask"])).to(dev)
                        ph_r = torch.from_numpy(np.ascontiguousarray(sub_r["pool_h128"])).to(dev)
                        hb_r = torch.from_numpy(np.ascontiguousarray(sub_r["hand_b"])).to(dev)
                        tctx_r = gen_bundle.techline_enc(ts_r, gs_r)
                        zb_r = gen_bundle.board_sum(ph_r.reshape(-1, 256), hb_r.reshape(-1, L.SPELL_CHANNELS, L.NUM_SPELLS)).reshape(-1, B_MAX, D_EMB)
                        zu_r = gen_bundle.board_agg(zb_r, bm_r)
                        gh_r, _ = gen_bundle.gen_t1(tctx_r, zu_r, gs_r)
                        cd_l, grp_l, q_l, v_l = [], [], [], []
                        for loc_g, (_, c_idx) in enumerate(sel_ho):
                            sub_c = r_g2_h[c_idx]
                            cd_l.append(sub_c["cand_delta"])
                            grp_l.append(np.full(len(c_idx), loc_g, dtype=np.int64))
                            q_l.append(sub_c["multi_ply_q"])
                            v_l.append(sub_c["visits"])
                        cd_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(cd_l, axis=0))).to(dev)
                        grp_t = torch.from_numpy(np.concatenate(grp_l, axis=0)).to(dev)
                        q_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(q_l, axis=0))).to(dev)
                        v_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(v_l, axis=0))).to(dev)
                        eg, vg2 = gen_bundle.gen_t2(gh_r, grp_t, cd_t)
                        ex["gen_t2_energy"] = float(gen_energy_loss(eg, grp_t, q_t, v_t, var_l2=gen_e_var_l2, wf_min_visits=gen_wf_min_v).item())
                        ex["gen_t2_v_mse"] = float((vg2 - q_t).pow(2).mean().item())
                        ex["gen_e_sd"] = gen_energy_sd(eg, grp_t, q_t)
                    if len(ho_bd_idx_h) > 0:
                        n_bd_h = len(ho_bd_idx_h)
                        sel_bd_h = ho_bd_idx_h[np.linspace(0, n_bd_h - 1, min(1024, n_bd_h)).round().astype(np.int64)]
                        sub_b = r_bd_h[sel_bd_h]
                        ph_b = torch.from_numpy(np.ascontiguousarray(sub_b["pool_h128"])).to(dev)
                        hb_b = torch.from_numpy(np.ascontiguousarray(sub_b["hand_b"])).to(dev)
                        tc_b = torch.from_numpy(np.ascontiguousarray(sub_b["tech_ctx"])).to(dev)
                        nph_b = torch.from_numpy(np.ascontiguousarray(sub_b["next_pool_h128"])).to(dev)
                        nhb_b = torch.from_numpy(np.ascontiguousarray(sub_b["next_hand_b"])).to(dev)
                        reg_c = torch.from_numpy(sub_b["regime_c"].astype(np.int64)).to(dev)
                        is_pos = torch.from_numpy(sub_b["is_pos"].astype(np.float32)).to(dev)
                        vis_b = torch.from_numpy(sub_b["visits"].astype(np.float32)).to(dev)
                        m_adj = torch.from_numpy(sub_b["m_b_adj"].astype(np.int64)).to(dev)
                        inc_b = torch.from_numpy(sub_b["inc_me"].astype(np.int64)).to(dev)
                        reb_b = torch.from_numpy(sub_b["reb_opp"].astype(np.int64)).to(dev)
                        m_rem = torch.from_numpy(sub_b["m_eff_rem"].astype(np.float32)).to(dev).unsqueeze(-1)
                        zb_e = gen_bundle.board_sum(ph_b, hb_b)
                        zb_next_tgt = gen_bundle.board_sum(nph_b, nhb_b)
                        e_vec = torch.stack([m_adj.float() * 0.1, inc_b.float() * 0.1, reb_b.float() * 0.1], dim=-1)
                        c_oh = F.one_hot(reg_c.clamp(0, NUM_REGIMES - 1), num_classes=NUM_REGIMES).float()
                        lf, z_next_p = gen_bundle.board_ebm(zb_e, tc_b, e_vec, c_oh)
                        ex["ebm_cdf"] = float(pareto_cdf_loss(lf, is_pos, vis_b).item())
                        if bool((is_pos > 0.5).any()):
                            ex["ebm_znext"] = float(z_next_loss(z_next_p, zb_next_tgt, mask=is_pos).item())
                            prop_m = (is_pos > 0.5) & (m_adj <= torch.floor(m_rem.squeeze(-1).clamp_min(0.0) + 1e-4).long())
                            if bool(prop_m.any()):
                                lc, lm, li, lr_ = gen_bundle.board_prop(zb_e[prop_m], tc_b[prop_m], m_rem[prop_m])
                                ex["prop_fkl"] = float(
                                    proposal_fkl_loss(
                                        lc, lm, li, lr_,
                                        reg_c[prop_m], m_adj[prop_m], inc_b[prop_m], reb_b[prop_m],
                                        weights=vis_b[prop_m], m_eff_rem=m_rem[prop_m],
                                    ).item()
                                )
                    tel_h = _compute_gen_telemetry(r_g1_h, r_bd_h)
                    for tk in ("p0_win", "p0_sq", "p0_v_g1_bias", "over_budget_mlbd_pos", "mlbd_regime1_pos"):
                        if tk in tel_h:
                            ex[tk] = tel_h[tk]

                if args.t1_node and n_ho1 > 0:
                    ex["pos_value_bce_excess"] = pv_bce / max(n_ho1, 1) - h1_ent
                ex |= {
                    "value_excess": val_exc / max(n_val, 1),
                    "node_excess": node_exc / max(n_node, 1),
                    "t1_excess": t1_exc / max(n_ho1, 1),
                    "value_mse": val_mse / max(n_val, 1),
                    "value_mse_rec": val_mse_rec_sum / max(n_val_rec, 1),
                    "node_mse": node_mse / max(n_node, 1),
                    "t1_mse": t1_mse / max(n_ho1, 1),
                }
                p_mean = prior_sum / max(n_rec, 1)
                h_mean = h_sum / max(n_rec, 1)
                return {
                    "prior": p_mean,
                    "prior_excess": p_mean - h_mean,
                    "value": val_bce / max(n_val, 1),
                    "node": node_bce / max(n_node, 1),
                    "t1_bce_excess": t1_bce / max(n_ho1, 1) - h1_ent,
                } | ex
        finally:
            for m, t_ in zip(mods_, modes):
                m.training = t_
            if torch.device(dev).type == "cuda":
                torch.cuda.empty_cache()

    def _eval_fixed_holdout():
        if torch.device(dev).type == "cuda":
            torch.cuda.empty_cache()
        fdir = args.fixed_holdout_dir
        f_bank = L.RosterBank(d_unit=d_unit)
        f_recs, f_kids, f_t2_rids = L.load_t2_arb([fdir], f_bank, sub=args.t2_sub, n_scalars=ns)
        f_t2_gctx = read_gctx_for_chunks([fdir], args.t2_sub, expected_n=len(f_recs)) if len(f_recs) else None
        f_r1, f_t1_rids, _ = L.load_t1_arb([fdir], f_bank, n_scalars=ns, world_rspell_channels=world_rspell_channels)
        f_t1_gctx = read_gctx_for_chunks([fdir], "t1", expected_n=len(f_r1)) if len(f_r1) else None
        if len(f_r1):
            m1 = np.isin(f_r1["stage"], (0, 3))
            f_r1, f_t1_rids = f_r1[m1], f_t1_rids[m1]
            if f_t1_gctx is not None:
                f_t1_gctx = f_t1_gctx.subset(m1)
        es_f, _, f_keep_e_g = L.ArbESet.from_dirs(
            [fdir], f_bank, dev, min_visits=args.energy_min_group_visits, n_scalars=ns,
            world_rspell_channels=world_rspell_channels,
        )
        if len(f_keep_e_g) > 0 and es_f.n == 0 and args.energy_min_group_visits > 0:
            print(
                f"[fixed_holdout] energy_min_group_visits={args.energy_min_group_visits} kept 0/{len(f_keep_e_g)} groups; "
                f"evaluating fixed_holdout energy with min_visits=0",
                flush=True,
            )
            es_f, _, f_keep_e_g = L.ArbESet.from_dirs(
                [fdir], f_bank, dev, min_visits=0, n_scalars=ns, world_rspell_channels=world_rspell_channels
            )
        f_e_gctx_raw = read_gctx_for_chunks([fdir], "t1e", expected_n=len(f_keep_e_g)) if len(f_keep_e_g) else None
        f_e_gctx = f_e_gctx_raw.subset(f_keep_e_g) if f_e_gctx_raw is not None else None
        f_bank.to_device(dev)
        ds_f = L.ArbT2Set(f_recs, f_kids, f_t2_rids, f_bank, dev, args.all_visit_targets, lv_slots=ls) if len(f_recs) else None
        ho_f = torch.arange(ds_f.n, device=dev) if ds_f is not None else torch.empty(0, dtype=torch.long, device=dev)
        xs1_f = L.ArbT1Set(f_r1, f_t1_rids, f_bank, dev) if len(f_r1) else None
        ys1_f = torch.from_numpy(f_r1["target"].astype(np.float32)).to(dev) if len(f_r1) else torch.empty(0, device=dev)
        stage1_f = xs1_f.stage if xs1_f is not None else None
        f_t1_caps = L.infer_t1_turn_cap(f_r1, gctx=f_t1_gctx) if len(f_r1) else np.zeros(0, dtype=np.int32)
        out1_f_np, has_out1_f_np = L.outcome_value_discounted(f_r1, turn_cap=f_t1_caps) if args.outcome_discount else _sl.outcome_value(f_r1)
        has_out1_f = torch.from_numpy(has_out1_f_np).to(dev)
        out1_f = torch.from_numpy(out1_f_np).to(dev)
        vis1_f = torch.from_numpy(f_r1["visits"].astype(np.float32)).to(dev) if len(f_r1) else torch.empty(0, device=dev)
        has_fast_vis_f = bool((vis1_f == 0).any().item()) if len(vis1_f) else False
        ho1_f = torch.arange(len(f_r1), device=dev)
        ho1_search_f = ho1_f[vis1_f[ho1_f] > 0] if has_fast_vis_f else ho1_f
        hoe_f_cpu = torch.arange(es_f.n, dtype=torch.int64) if es_f.n > 0 else torch.empty(0, dtype=torch.int64)
        f_r_g1, _, f_r_g2, _, f_g2_groups = read_gen_t1_t2_paired([fdir])
        if mlbd_weight > 0.0:
            f_r_bd, _ = read_gen_chunks([fdir], "board_ebm", MLBD_MAGIC, MLBD_DTYPE)
        else:
            f_r_bd = np.zeros(0, dtype=MLBD_DTYPE)
        f_g_t1_min_v = int(args.t1_min_visits) if int(args.t1_min_visits) > 0 else 1
        f_ho_g1_idx = np.flatnonzero(f_r_g1["visits"] >= f_g_t1_min_v) if len(f_r_g1) else np.zeros(0, dtype=np.int64)
        if len(f_r_g1) and len(f_ho_g1_idx) == 0:
            f_ho_g1_idx = np.arange(len(f_r_g1), dtype=np.int64)
        f_ho_bd_idx = np.arange(len(f_r_bd), dtype=np.int64)
        has_f_gen = bool(len(f_ho_g1_idx) or len(f_g2_groups) or len(f_ho_bd_idx))
        try:
            return holdout(
                ds=ds_f, ho=ho_f, xs1=xs1_f, ys1=ys1_f, vis1=vis1_f, out1=out1_f, has_out1=has_out1_f, stage1=stage1_f,
                has_fast_vis=has_fast_vis_f, ho1=ho1_f, ho1_search=ho1_search_f, es=es_f, hoe_cpu=hoe_f_cpu,
                include_gen=has_f_gen,
                r_g1_h=f_r_g1, ho_g1_idx_h=f_ho_g1_idx, r_g2_h=f_r_g2, g2_groups_ho_h=f_g2_groups,
                r_bd_h=f_r_bd, ho_bd_idx_h=f_ho_bd_idx,
                t2_gctx_h=f_t2_gctx, t1_gctx_h=f_t1_gctx, e_gctx_h=f_e_gctx,
            )
        finally:
            del ds_f, xs1_f, es_f, f_bank, ho_f, ys1_f, out1_f, has_out1_f, vis1_f
            if torch.device(dev).type == "cuda":
                torch.cuda.empty_cache()

    base = None if args.skip_holdout_before else holdout()
    if base is not None:
        print("holdout before:", json.dumps(base), flush=True)
    fixed_base = None
    skip_fixed_before = bool(args.skip_holdout_before or getattr(args, "skip_fixed_holdout_before", False))
    if args.fixed_holdout_dir is not None and not skip_fixed_before:
        fixed_base = _eval_fixed_holdout()
        print("fixed_holdout before:", json.dumps(fixed_base), flush=True)

    # --- 4. Optimizer, `--opt-init`, Scheduler, SWA/EMA ---
    w0 = {
        k: v.detach().clone()
        for k, v in (
            list(net1.state_dict().items())
            + [("t2." + k, v) for k, v in t2.state_dict().items()]
            + [("t0." + k, v) for k, v in t0_net.state_dict().items()]
            + [("gen." + k, v) for k, v in gen_bundle.state_dict().items()]
        )
    }
    raw_tls = getattr(args, "trunk_lr_scale", None)
    # Guard (#160.2 / #161):
    # (a) Under full joint `--generaling` RL (complete `t1` + `t2` + `t1e` present), PosNetArb
    #     (`t0_net` + `trunk`) trains jointly at `trunk_lr_scale = 1.0` (matching s*-era board
    #     training with `--freeze-bn`), unless `--freeze-trunk` or `--trunk-lr-scale` is passed.
    # (b) Whenever `t1/` is present WITHOUT BOTH `t2/` AND `t1e/` (partial board data), or when NO
    #     board chunks exist at all (pure `MLG1`/`MLG2`/`MLBD` RL), freeze `t0_net`, `trunk`, AND `t2`
    #     and skip partial board losses so `t2.blocks`/`phead`/`ehead` can NEVER drift!
    has_t2_tr = ds is not None and len(tr) > 0
    has_t1_tr = xs1 is not None and len(tr1) > 0
    has_t1e_tr = es is not None and len(tre_cpu) > 0
    partial_t1_only = has_t1_tr and not (has_t2_tr and has_t1e_tr)
    no_board_data = not (has_t2_tr or has_t1_tr or has_t1e_tr)
    freeze_t2_board = (partial_t1_only or no_board_data) and (not args.energy_only)
    if partial_t1_only:
        print(
            f"[split-global guard] partial board data (t1={len(tr1)}, t2={len(tr)}, t1e={len(tre_cpu)}): "
            "freezing t0/net1/t2 and skipping partial t1 loss so tier2/tier2_energy cannot drift!",
            flush=True,
        )
    if raw_tls is None:
        trunk_lr_scale = 0.0 if (args.freeze_trunk or freeze_t2_board) else 1.0
    else:
        trunk_lr_scale = 0.0 if (args.freeze_trunk or freeze_t2_board) else float(raw_tls)
    eff_freeze_trunk = bool(args.freeze_trunk or freeze_t2_board or trunk_lr_scale <= 0.0)

    if args.energy_only:
        for p in list(t0_net.parameters()) + list(net1.parameters()) + list(t2.parameters()) + list(gen_bundle.parameters()):
            p.requires_grad_(False)
        main_named = [(f"t2.ehead.{n}", p) for n, p in t2.ehead.named_parameters()]
        for _, p in main_named:
            p.requires_grad_(True)
        named_param_sets = [("main", main_named, args.lr)]
        args.bn_recal = 0
    elif freeze_t2_board:
        for p in list(t0_net.parameters()) + list(trunk.parameters()) + list(t2.parameters()):
            p.requires_grad_(False)
        main_named = [(f"gen.{n}", p) for n, p in gen_bundle.named_parameters()]
        named_param_sets = [("main", main_named, args.lr)]
        args.bn_recal = 0
    elif eff_freeze_trunk:
        for p in list(t0_net.parameters()) + list(trunk.parameters()):
            p.requires_grad_(False)
        main_named = (
            [(f"t2.{n}", p) for n, p in t2.named_parameters()]
            + [(f"gen.{n}", p) for n, p in gen_bundle.named_parameters()]
        )
        named_param_sets = [("main", main_named, args.lr)]
    elif abs(trunk_lr_scale - 1.0) > 1e-6:
        named_param_sets = [
            (
                "main",
                [(f"t2.{n}", p) for n, p in t2.named_parameters()]
                + [(f"gen.{n}", p) for n, p in gen_bundle.named_parameters()],
                args.lr,
            ),
            (
                "trunk",
                [(f"t0.{n}", p) for n, p in t0_net.named_parameters()]
                + [(f"net1.{n}", p) for n, p in net1.named_parameters()],
                args.lr * trunk_lr_scale,
            ),
        ]
    else:
        # Exact canonical order matching `upgrade_to_generaling.remap_opt_payload`!
        main_named = (
            [(f"t0.{n}", p) for n, p in t0_net.named_parameters()]
            + [(f"t2.{n}", p) for n, p in t2.named_parameters()]
            + [(f"net1.{n}", p) for n, p in net1.named_parameters()]
            + [(f"gen.{n}", p) for n, p in gen_bundle.named_parameters()]
        )
        named_param_sets = [("main", main_named, args.lr)]

    groups, group_names, group_shapes, clip_param_lists = L._build_opt_groups(named_param_sets, args.wd, args.adam_no_decay_1d)
    use_fused_opt = torch.device(dev).type == "cuda"
    try:
        opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd, fused=use_fused_opt)
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)

    if args.average or float(args.epochs) <= 0.0:
        steps = 0
    elif args.energy_only:
        steps = max(int(round(args.epochs * len(tre_cpu) / max(args.energy_batch, 1))), 1)
    elif freeze_t2_board:
        n_base = max(len(tr_g1_idx), len(g2_groups_tr), len(tr_bd_idx), 1)
        steps = max(int(round(args.epochs * n_base / max(args.batch, 1))), 1)
    elif len(tr) > 0:
        steps = max(int(round(args.epochs * len(tr) / max(args.batch, 1))), 1)
    else:
        n_base = max(len(tr1), len(tr_g1_idx), len(g2_groups_tr), len(tr_bd_idx), 1)
        steps = max(int(round(args.epochs * n_base / max(args.batch, 1))), 1)

    opt_compat = L._opt_compat_dict(
        group_names, group_shapes, args.lr, args.wd, args.adam_no_decay_1d,
        args.t2_per_record_norm, t2_stage_weights, eff_freeze_trunk, args.energy_only,
        bn_crc_before,
    )
    opt_warm_loaded, opt_init_msg = L._try_load_opt_init(opt, args.opt_init, opt_compat, dev) if steps > 0 else (False, None)
    sched, opt_sched_name, mean_lr_main = L._build_scheduler(opt, groups, steps, opt_warm_loaded, bool(args.opt_init), args.opt_warm_schedule)
    if opt_init_msg is not None:
        print(f"{opt_init_msg}; schedule={opt_sched_name} (mean_lr={mean_lr_main:.3e})", flush=True)

    t0_net.train(not (args.energy_only or eff_freeze_trunk))
    trunk.train(not (args.energy_only or eff_freeze_trunk))
    t2.train(not (args.energy_only or freeze_t2_board))
    gen_bundle.train(not args.energy_only)

    bn_all = [m for m in list(t0_net.modules()) + list(net1.modules()) + list(t2.modules()) if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    ehead_bns = [m for m in t2.ehead.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    train_ehead_bn = bool(ehead_bns) and (args.energy_only or fresh_ehead) and (not args.freeze_bn)
    if args.freeze_bn:
        for m in bn_all:
            m.eval()
    elif args.bn_momentum is not None:
        for m in bn_all:
            m.momentum = args.bn_momentum
    bn_mom_restore = args.bn_momentum if (args.bn_momentum is not None and not args.freeze_bn) else 0.1
    if args.energy_only:
        t0_net.eval()
        trunk.eval()
        t2.eval()
        gen_bundle.eval()
    if train_ehead_bn:
        for m in ehead_bns:
            m.train()

    use_wavg = (args.swa_start > 0.0) or (args.ema_decay > 0.0)
    swa_start_step = int(args.swa_start * steps) if args.swa_start > 0.0 else 0
    wavg_params = []
    wavg_state = None
    wavg_bufs = []
    wavg_ps = []
    wavg_all_fp32 = False
    wavg_count = 0
    if use_wavg:
        wavg_mods = [("t0", t0_net), ("net1", net1), ("t2", t2), ("gen", gen_bundle)]
        wavg_params = [
            (f"{mk}.{pk}", p)
            for mk, m in wavg_mods
            for pk, p in m.named_parameters()
            if p.requires_grad and p.dtype.is_floating_point
        ]
        wavg_state = {k: torch.zeros_like(p, dtype=torch.float32) for k, p in wavg_params}
        wavg_bufs = [wavg_state[k] for k, _ in wavg_params]
        wavg_ps = [p.detach() for _, p in wavg_params]
        wavg_all_fp32 = bool(wavg_ps) and all(p.dtype == torch.float32 for p in wavg_ps)

    gn_sum = torch.zeros((), device=dev, dtype=torch.float32)
    gn_max = torch.zeros((), device=dev, dtype=torch.float32)
    gn_cnt = torch.zeros((), device=dev, dtype=torch.int64)
    gn_zero = torch.zeros((), device=dev, dtype=torch.float32)
    mod_param_lists = {
        "board": [
            p for p in list(t0_net.parameters()) + list(net1.parameters()) + list(t2.parameters()) + list(gen_bundle.post_film.parameters())
            if p.requires_grad
        ],
        "gen_core": [
            p for m in (gen_bundle.techline_enc, gen_bundle.board_sum, gen_bundle.board_agg, gen_bundle.gen_t1, gen_bundle.gen_t2)
            for p in m.parameters()
            if p.requires_grad
        ],
        "board_ebm": [
            p for m in (gen_bundle.board_ebm, gen_bundle.board_prop)
            for p in m.parameters()
            if p.requires_grad
        ],
    }
    gn_mod_sum = {k: torch.zeros((), device=dev, dtype=torch.float32) for k in mod_param_lists}
    gn_mod_max = {k: torch.zeros((), device=dev, dtype=torch.float32) for k in mod_param_lists}
    gn_mod_cnt = {k: torch.zeros((), device=dev, dtype=torch.int64) for k in mod_param_lists}

    def _measure_and_clip_grads():
        nonlocal gn_sum, gn_max, gn_cnt
        for mk, mpl in mod_param_lists.items():
            if not mpl:
                continue
            mgn = L._global_grad_norm(mpl)
            if mgn is not None:
                mgn_f = mgn.float()
                mfin = torch.isfinite(mgn_f)
                mgn_safe = torch.where(mfin, mgn_f, gn_zero)
                gn_mod_sum[mk] = gn_mod_sum[mk] + mgn_safe
                gn_mod_max[mk] = torch.maximum(gn_mod_max[mk], mgn_safe)
                gn_mod_cnt[mk] = gn_mod_cnt[mk] + mfin.to(torch.int64)
        gn = None
        if args.grad_clip > 0.0:
            for ci, pl in enumerate(clip_param_lists):
                n_ = torch.nn.utils.clip_grad_norm_(pl, args.grad_clip)
                if ci == 0:
                    gn = n_
        elif clip_param_lists:
            gn = L._global_grad_norm(clip_param_lists[0])
        if gn is not None:
            gn_f = gn.float()
            fin = torch.isfinite(gn_f)
            gn_safe = torch.where(fin, gn_f, gn_zero)
            gn_sum = gn_sum + gn_safe
            gn_max = torch.maximum(gn_max, gn_safe)
            gn_cnt = gn_cnt + fin.to(torch.int64)

    def _wavg_update(step_i):
        nonlocal wavg_count
        if not use_wavg:
            return
        with torch.no_grad():
            if args.swa_start > 0.0:
                if step_i >= swa_start_step:
                    wavg_count += 1
                    if wavg_all_fp32 and hasattr(torch, "_foreach_add_"):
                        torch._foreach_add_(wavg_bufs, wavg_ps)
                    else:
                        for k_, p_ in wavg_params:
                            wavg_state[k_].add_(p_.detach().float())
            else:
                d_ = args.ema_decay
                wavg_count += 1
                if wavg_all_fp32 and hasattr(torch, "_foreach_mul_") and hasattr(torch, "_foreach_add_"):
                    torch._foreach_mul_(wavg_bufs, d_)
                    torch._foreach_add_(wavg_bufs, wavg_ps, alpha=1.0 - d_)
                else:
                    for k_, p_ in wavg_params:
                        wavg_state[k_].mul_(d_).add_(p_.detach().float(), alpha=1.0 - d_)

    # --- 5. Main Joint Split-Global + Generaling RL Training Loop ---
    # Scale GenCore & BoardEbm batch sizes (and substeps if needed) proportionally to
    # `args.epochs * len(stream) / steps` so adding 2-3x `g*_genaux` generaling-only auxiliary
    # data visits the full target epoch share without starving or slowing down board steps.
    g_bs_base = min(max(int(args.batch) // 2, 16), 256)
    g2_bs_base = max(g_bs_base // 4, 4)
    gen_batch_plan = {
        "mlg1": 0, "mlg1_sub": 0,
        "mlg2_groups": 0, "mlg2_sub": 0,
        "mlbd": 0, "mlbd_sub": 0,
    }
    if train_generaling and has_gen_data and steps > 0:
        def _plan_gen_stream(n_items, base_bs, max_bs, max_sub=4):
            if n_items <= 0:
                return 0, 0
            want = max(base_bs, int(math.ceil(max(float(args.epochs), 1e-6) * n_items / max(steps, 1))))
            if want <= max_bs:
                return min(want, n_items), 1
            sub = min(max_sub, max(1, int(math.ceil(want / max_bs))))
            per_sub = min(max_bs, n_items, max(1, int(math.ceil(want / sub))))
            return per_sub, sub

        g1_bs, g1_sub = _plan_gen_stream(len(tr_g1_idx), g_bs_base, 2048, max_sub=4)
        g2_bs, g2_sub = _plan_gen_stream(len(g2_groups_tr), g2_bs_base, 1024, max_sub=4)
        if mlbd_weight > 0.0:
            bd_bs, bd_sub = _plan_gen_stream(len(tr_bd_idx), g_bs_base, 4096, max_sub=4)
        else:
            bd_bs, bd_sub = 0, 0
        gen_batch_plan = {
            "mlg1": int(g1_bs), "mlg1_sub": int(g1_sub),
            "mlg2_groups": int(g2_bs), "mlg2_sub": int(g2_sub),
            "mlbd": int(bd_bs), "mlbd_sub": int(bd_sub),
        }
        print(
            f"gen_batches (scaled to {steps} steps x epochs={args.epochs}): "
            f"mlg1={g1_bs}x{g1_sub} (tr={len(tr_g1_idx)}), "
            f"mlg2_grp={g2_bs}x{g2_sub} (tr={len(g2_groups_tr)}), "
            f"mlbd={bd_bs}x{bd_sub} (tr={len(tr_bd_idx)}, w={mlbd_weight})",
            flush=True,
        )

    # Cap per-step Tier-2 energy batch so larger replay windows don't over-train the shorter
    # `energy_max_gens` slice past ~1.5 epochs/gen (e.g. WINDOW=24 x max_gens=4 was 4.7 ep/gen!).
    eff_energy_batch = int(args.energy_batch)
    if (not args.energy_only) and es is not None and len(tre_cpu) > 0 and steps > 0:
        max_e_epochs = max(float(args.epochs) * 3.0, 1.5)
        e_cap = max(32, int(round(max_e_epochs * len(tre_cpu) / max(steps, 1))))
        eff_energy_batch = min(int(args.energy_batch), len(tre_cpu), e_cap)
        eff_e_ep = (steps * eff_energy_batch) / max(len(tre_cpu), 1)
        print(
            f"energy_batch: {eff_energy_batch} (base={args.energy_batch}, tr_groups={len(tre_cpu)}, "
            f"max_gens={args.energy_max_gens}, ~{eff_e_ep:.2f} ep/gen)",
            flush=True,
        )

    t_train = time.time()
    for step in range(steps):
        if args.freeze_bn:
            for m in bn_all:
                m.eval()

        if args.energy_only:
            opt.zero_grad(set_to_none=True)
            eg_b = tre_cpu[torch.randint(len(tre_cpu), (min(args.energy_batch, len(tre_cpu)),))]
            le, _ = _split_global_energy_loss_arb(
                t0_net, trunk, adapter, gen_bundle.post_film, es, eg_b,
                grad_trunk=False, max_kids=args.energy_chunk_kids, backward_scale=1.0,
                amp_ctx=amp_ctx, scaler=scaler, detach_body=True,
                gctx=e_gctx, techline_enc=gen_bundle.techline_enc,
            )
            if scaler.is_enabled():
                scaler.unscale_(opt)
                _measure_and_clip_grads()
                scaler.step(opt)
                scaler.update()
            else:
                _measure_and_clip_grads()
                opt.step()
            _wavg_update(step)
            sched.step()
            if step % max(steps // 10, 1) == 0 or step == steps - 1:
                print(f"step {step}/{steps} energy {le.item():.4f} ({time.time() - t_train:.0f}s)", flush=True)
            continue

        opt.zero_grad(set_to_none=True)
        lp = lv = ln = l1 = le = torch.zeros((), device=dev)
        lg_val = 0.0

        # A. Board T2 loss (Split-Global)
        if (not freeze_t2_board) and ds is not None and len(tr) > 0:
            idx = t2_batch()
            with amp_ctx():
                lp, lv, ln, _ = _split_global_losses_arb(
                    t0_net, trunk, adapter, gen_bundle.post_film, ds, idx,
                    grad_trunk=not (eff_freeze_trunk or args.t2_detach),
                    node_visit_n0=args.node_visit_n0,
                    gctx=t2_gctx, techline_enc=gen_bundle.techline_enc,
                    techline_grad_scale=techline_board_grad_scale,
                )

        # B. Board T1 loss (Split-Global)
        if (not freeze_t2_board) and xs1 is not None and len(tr1) > 0:
            b1 = tr1[torch.randint(len(tr1), (min(args.t1_batch, len(tr1)),), device=dev)]
            fo_arg = is_fast_out if has_fast_vis else None
            rsp1, rdr1 = xs1.batch_spell_inputs(b1)
            if eff_freeze_trunk:
                with torch.no_grad(), amp_ctx():
                    rb, rt, rs, rr, rtbl, rt0_ctx, rnecro = xs1.batch_inputs(t0_net, b1)
                    rs_c = canonicalize_rscal_global(rs, strip_money_from_nw=True)
                    h1, b28, rstat = trunk.forward_trunk_with_base(rb, rt, rs_c, rr, rtbl, rt0_ctx, rnecro=rnecro, rdur=rdr1)
                with amp_ctx():
                    gscal = extract_global_scal(rs)
                    z0 = torch.zeros(len(b1), D_EMB, device=dev, dtype=gscal.dtype)
                    tctx = _resolve_tctx(t1_gctx, gen_bundle.techline_enc, b1, dev, gscal.dtype, grad_scale=techline_board_grad_scale)
                    fgb = gen_bundle.post_film(gscal, z0, tctx)
                    pidx = torch.arange(len(b1), device=dev, dtype=torch.int32)
                    v_node, v_pos = adapter.forward_root_logits_both(
                        h1, b28, rstat, rs_c, rr, rt0_ctx, pidx, rsp1, gscal, fgb, rdur=rdr1
                    )
            else:
                with amp_ctx():
                    rb, rt, rs, rr, rtbl, rt0_ctx, rnecro = xs1.batch_inputs(t0_net, b1)
                    rs_c = canonicalize_rscal_global(rs, strip_money_from_nw=True)
                    h1, b28, rstat = trunk.forward_trunk_with_base(rb, rt, rs_c, rr, rtbl, rt0_ctx, rnecro=rnecro, rdur=rdr1)
                    gscal = extract_global_scal(rs)
                    z0 = torch.zeros(len(b1), D_EMB, device=dev, dtype=gscal.dtype)
                    tctx = _resolve_tctx(t1_gctx, gen_bundle.techline_enc, b1, dev, gscal.dtype, grad_scale=techline_board_grad_scale)
                    fgb = gen_bundle.post_film(gscal, z0, tctx)
                    pidx = torch.arange(len(b1), device=dev, dtype=torch.int32)
                    v_node, v_pos = adapter.forward_root_logits_both(
                        h1, b28, rstat, rs_c, rr, rt0_ctx, pidx, rsp1, gscal, fgb, rdur=rdr1
                    )
            v1_l = v_node if args.t1_node else v_pos
            l1 = L.t1_loss_from_logit(
                v1_l, ys1, b1, out1, has_out1, args.outcome_weight,
                fast_out=fo_arg, vis=vis1, visit_n0=args.t1_visit_n0,
                turn=turn1, outcome_weight_min=args.outcome_weight_min, outcome_weight_max=args.outcome_weight_max,
            )
            if args.t1_node:
                l1 = l1 + L.t1_loss_from_logit(
                    v_pos, ys1, b1, out1, has_out1, args.outcome_weight,
                    fast_out=fo_arg, vis=vis1, visit_n0=args.t1_visit_n0,
                    turn=turn1, outcome_weight_min=args.outcome_weight_min, outcome_weight_max=args.outcome_weight_max,
                )

        # C. Board T1E Energy loss (Split-Global, shift-invariant pairwise_ver + --energy-var-l2)
        if (not freeze_t2_board) and es is not None and len(tre_cpu) > 0 and args.energy_weight > 0:
            eg_b = tre_cpu[torch.randint(len(tre_cpu), (min(eff_energy_batch, len(tre_cpu)),))]
            le, _ = _split_global_energy_loss_arb(
                t0_net, trunk, adapter, gen_bundle.post_film, es, eg_b,
                grad_trunk=not (eff_freeze_trunk or args.t2_detach),
                max_kids=args.energy_chunk_kids, backward_scale=args.energy_weight,
                amp_ctx=amp_ctx, scaler=scaler, detach_body=args.energy_detach,
                gctx=e_gctx, techline_enc=gen_bundle.techline_enc,
                techline_grad_scale=techline_board_grad_scale,
            )

        # D. Joint Generaling Engine 1 + Engine 2 losses (`MLG1` / `MLG2` / `MLBD`)
        l_gen = None
        if train_generaling and has_gen_data:
            g1_bs = gen_batch_plan["mlg1"]
            g1_sub = gen_batch_plan["mlg1_sub"]
            if len(tr_g1_idx) > 0 and g1_bs > 0 and g1_sub > 0:
                l_g1_tot = None
                n_g1_draw = min(g1_bs, len(tr_g1_idx))
                for _ in range(g1_sub):
                    sel = tr_g1_idx[rng_np.integers(0, len(tr_g1_idx), size=n_g1_draw)]
                    sub = r_g1[sel]
                    ts = torch.from_numpy(np.ascontiguousarray(sub["tech_slots"])).to(dev, non_blocking=True)
                    gs = torch.from_numpy(np.ascontiguousarray(sub["gen_scal"])).to(dev, non_blocking=True)
                    bm = torch.from_numpy(np.ascontiguousarray(sub["board_mask"])).to(dev, non_blocking=True)
                    ph = torch.from_numpy(np.ascontiguousarray(sub["pool_h128"])).to(dev, non_blocking=True)
                    hb = torch.from_numpy(np.ascontiguousarray(sub["hand_b"])).to(dev, non_blocking=True)
                    sq = torch.from_numpy(np.ascontiguousarray(sub["search_q"])).to(dev, non_blocking=True)
                    oc = torch.from_numpy(np.ascontiguousarray(r_g1_oc[sel])).to(dev, non_blocking=True)
                    tw = torch.from_numpy(np.ascontiguousarray(sub["t1_world_v"])).to(dev, non_blocking=True)
                    with amp_ctx():
                        tctx = gen_bundle.techline_enc(ts, gs)
                        zb = gen_bundle.board_sum(ph.reshape(-1, 256), hb.reshape(-1, L.SPELL_CHANNELS, L.NUM_SPELLS)).reshape(-1, B_MAX, D_EMB)
                        zu = gen_bundle.board_agg(zb, bm)
                        _, v_g1 = gen_bundle.gen_t1(tctx, zu, gs)
                    with L._fp32():
                        v_g1_f = v_g1.float()
                        l_g1 = (v_g1_f - sq).pow(2).mean()
                        if gen_tw_weight > 0.0:
                            m_tw = tw >= 0.0
                            n_tw = m_tw.float().sum()
                            l_tw = ((v_g1_f - tw).pow(2) * m_tw.float()).sum() / n_tw.clamp_min(1.0)
                            l_g1 = l_g1 + gen_tw_weight * torch.where(n_tw > 0.0, l_tw, l_g1.new_zeros(()))
                        if gen_outcome_weight > 0.0:
                            m_oc = oc >= 0.0
                            n_oc = m_oc.float().sum()
                            l_oc = ((v_g1_f - oc).pow(2) * m_oc.float()).sum() / n_oc.clamp_min(1.0)
                            l_g1 = l_g1 + gen_outcome_weight * torch.where(n_oc > 0.0, l_oc, l_g1.new_zeros(()))
                        l_g1 = gen_v_scale * l_g1
                        act_zb = zb.float()[bm > 0.5]
                        l_vic = vicreg_loss(act_zb) if len(act_zb) >= 4 else (v_g1_f.sum() * 0.0)
                        l_part = (l_g1 + 0.1 * l_vic) / float(g1_sub)
                    l_g1_tot = l_part if l_g1_tot is None else (l_g1_tot + l_part)
                l_gen = l_g1_tot if l_gen is None else (l_gen + l_g1_tot)

            g2_bs = gen_batch_plan["mlg2_groups"]
            g2_sub = gen_batch_plan["mlg2_sub"]
            if len(g2_tr_root_ids) > 0 and g2_bs > 0 and g2_sub > 0:
                l_g2_tot = None
                ng_b = min(g2_bs, len(g2_tr_root_ids))
                for _ in range(g2_sub):
                    g_sel = rng_np.integers(0, len(g2_tr_root_ids), size=ng_b)
                    root_ids = g2_tr_root_ids[g_sel]
                    sub_r = r_g1[root_ids]
                    ts_r = torch.from_numpy(np.ascontiguousarray(sub_r["tech_slots"])).to(dev, non_blocking=True)
                    gs_r = torch.from_numpy(np.ascontiguousarray(sub_r["gen_scal"])).to(dev, non_blocking=True)
                    bm_r = torch.from_numpy(np.ascontiguousarray(sub_r["board_mask"])).to(dev, non_blocking=True)
                    ph_r = torch.from_numpy(np.ascontiguousarray(sub_r["pool_h128"])).to(dev, non_blocking=True)
                    hb_r = torch.from_numpy(np.ascontiguousarray(sub_r["hand_b"])).to(dev, non_blocking=True)
                    sel_starts = g2_tr_starts[g_sel]
                    sel_lens = g2_tr_lens[g_sel]
                    tot_c = int(sel_lens.sum())
                    grp_np = np.repeat(np.arange(ng_b, dtype=np.int64), sel_lens)
                    # Vectorized CSR expansion: flat_idx = repeat(starts, lens) + (arange(tot_c) - repeat(cumsum(lens)-lens, lens))
                    cum_l = np.cumsum(sel_lens)
                    base_c = cum_l - sel_lens
                    flat_c = np.repeat(sel_starts - base_c, sel_lens) + np.arange(tot_c, dtype=np.int64)
                    cd_t = torch.from_numpy(g2_tr_cd[flat_c]).to(dev, non_blocking=True)
                    grp_t = torch.from_numpy(grp_np).to(dev, non_blocking=True)
                    q_t = torch.from_numpy(g2_tr_q[flat_c]).to(dev, non_blocking=True)
                    v_t = torch.from_numpy(g2_tr_v[flat_c]).to(dev, non_blocking=True)
                    with amp_ctx():
                        tctx_r = gen_bundle.techline_enc(ts_r, gs_r)
                        zb_r = gen_bundle.board_sum(ph_r.reshape(-1, 256), hb_r.reshape(-1, L.SPELL_CHANNELS, L.NUM_SPELLS)).reshape(-1, B_MAX, D_EMB)
                        zu_r = gen_bundle.board_agg(zb_r, bm_r)
                        gh_r, _ = gen_bundle.gen_t1(tctx_r, zu_r, gs_r)
                        eg, vg2 = gen_bundle.gen_t2(gh_r, grp_t, cd_t)
                    with L._fp32():
                        l_g2_e = gen_energy_loss(
                            eg, grp_t, q_t, v_t,
                            var_l2=gen_e_var_l2, wf_min_visits=gen_wf_min_v, dq_margin=gen_e_dq_margin,
                        )
                        l_g2_v = (vg2.float() - q_t).pow(2).mean()
                        l_g2 = (gen_e_weight * l_g2_e + gen_v_scale * l_g2_v) / float(g2_sub)
                    l_g2_tot = l_g2 if l_g2_tot is None else (l_g2_tot + l_g2)
                l_gen = l_g2_tot if l_gen is None else (l_gen + l_g2_tot)

            bd_bs = gen_batch_plan["mlbd"]
            bd_sub = gen_batch_plan["mlbd_sub"]
            if mlbd_weight > 0.0 and len(tr_bd_idx) > 0 and bd_bs > 0 and bd_sub > 0:
                l_ebm_tot = None
                n_bd_draw = min(bd_bs, len(tr_bd_idx))
                for _ in range(bd_sub):
                    sel_b = tr_bd_idx[rng_np.integers(0, len(tr_bd_idx), size=n_bd_draw)]
                    sub_b = r_bd[sel_b]
                    ph_b = torch.from_numpy(np.ascontiguousarray(sub_b["pool_h128"])).to(dev, non_blocking=True)
                    hb_b = torch.from_numpy(np.ascontiguousarray(sub_b["hand_b"])).to(dev, non_blocking=True)
                    tc_b = torch.from_numpy(np.ascontiguousarray(sub_b["tech_ctx"])).to(dev, non_blocking=True)
                    nph_b = torch.from_numpy(np.ascontiguousarray(sub_b["next_pool_h128"])).to(dev, non_blocking=True)
                    nhb_b = torch.from_numpy(np.ascontiguousarray(sub_b["next_hand_b"])).to(dev, non_blocking=True)
                    reg_c = torch.from_numpy(sub_b["regime_c"].astype(np.int64)).to(dev, non_blocking=True)
                    is_pos = torch.from_numpy(sub_b["is_pos"].astype(np.float32)).to(dev, non_blocking=True)
                    vis_b = torch.from_numpy(sub_b["visits"].astype(np.float32)).to(dev, non_blocking=True)
                    m_adj = torch.from_numpy(sub_b["m_b_adj"].astype(np.int64)).to(dev, non_blocking=True)
                    inc_b = torch.from_numpy(sub_b["inc_me"].astype(np.int64)).to(dev, non_blocking=True)
                    reb_b = torch.from_numpy(sub_b["reb_opp"].astype(np.int64)).to(dev, non_blocking=True)
                    m_rem = torch.from_numpy(sub_b["m_eff_rem"].astype(np.float32)).to(dev, non_blocking=True).unsqueeze(-1)
                    with torch.no_grad(), amp_ctx():
                        zb_e = gen_bundle.board_sum(ph_b, hb_b)
                        zb_next_tgt = gen_bundle.board_sum(nph_b, nhb_b)
                    e_vec = torch.stack([m_adj.float() * 0.1, inc_b.float() * 0.1, reb_b.float() * 0.1], dim=-1)
                    c_oh = F.one_hot(reg_c.clamp(0, NUM_REGIMES - 1), num_classes=NUM_REGIMES).float()
                    with amp_ctx():
                        lf, z_next_p = gen_bundle.board_ebm(zb_e, tc_b, e_vec, c_oh)
                    with L._fp32():
                        l_cdf = pareto_cdf_loss(lf.float(), is_pos, vis_b)
                        l_zn = z_next_loss(z_next_p.float(), zb_next_tgt.float(), mask=is_pos) if bool((is_pos > 0.5).any()) else (lf.float().sum() * 0.0)
                        prop_m = (is_pos > 0.5) & (m_adj <= torch.floor(m_rem.squeeze(-1).clamp_min(0.0) + 1e-4).long())
                        if bool(prop_m.any()):
                            with amp_ctx():
                                lc, lm, li, lr_ = gen_bundle.board_prop(zb_e[prop_m], tc_b[prop_m], m_rem[prop_m])
                            l_prop = proposal_fkl_loss(
                                lc.float(), lm.float(), li.float(), lr_.float(),
                                reg_c[prop_m], m_adj[prop_m], inc_b[prop_m], reb_b[prop_m],
                                weights=vis_b[prop_m], m_eff_rem=m_rem[prop_m],
                            )
                        else:
                            l_prop = lf.float().sum() * 0.0
                        l_ebm = mlbd_weight * (l_cdf + l_zn + l_prop) / float(bd_sub)
                    l_ebm_tot = l_ebm if l_ebm_tot is None else (l_ebm_tot + l_ebm)
                l_gen = l_ebm_tot if l_gen is None else (l_gen + l_ebm_tot)

            if l_gen is not None:
                lg_val = float(l_gen.detach().item())

        # Combine non-already-backwarded losses (`le` already backwarded via `backward_scale`!)
        loss = args.prior_weight * lp + args.value_weight * (lv + ln) + args.t1_weight * l1
        if l_gen is not None:
            loss = loss + l_gen
        if loss.requires_grad:
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
        if scaler.is_enabled():
            scaler.unscale_(opt)
            _measure_and_clip_grads()
            scaler.step(opt)
            scaler.update()
        else:
            _measure_and_clip_grads()
            opt.step()
        _wavg_update(step)
        sched.step()
        if step % max(steps // 10, 1) == 0 or step == steps - 1:
            gen_s = f" gen {lg_val:.4f}" if (train_generaling and has_gen_data) else ""
            print(
                f"step {step}/{steps} prior {lp.item():.4f} value {lv.item():.4f} "
                f"node {ln.item():.4f} t1 {l1.item():.4f} energy {le.item():.4f}{gen_s} "
                f"({time.time() - t_train:.0f}s)",
                flush=True,
            )

    grad_norm_mean = grad_norm_max = None
    grad_norm_modules = None
    if steps > 0:
        gn_steps = int(gn_cnt.item())
        grad_norm_mean = float((gn_sum / max(gn_steps, 1)).item()) if gn_steps > 0 else 0.0
        grad_norm_max = float(gn_max.item()) if gn_steps > 0 else 0.0
        grad_norm_modules = {}
        for mk in ("board", "gen_core", "board_ebm"):
            mcnt = int(gn_mod_cnt[mk].item())
            mmean = float((gn_mod_sum[mk] / max(mcnt, 1)).item()) if mcnt > 0 else 0.0
            mmax = float(gn_mod_max[mk].item()) if mcnt > 0 else 0.0
            grad_norm_modules[mk] = {"mean": mmean, "max": mmax, "steps": mcnt}
        print(
            f"grad_norm: mean={grad_norm_mean:.4f} max={grad_norm_max:.4f} steps={gn_steps} "
            f"board=(mean={grad_norm_modules['board']['mean']:.4f},max={grad_norm_modules['board']['max']:.4f}) "
            f"gen_core=(mean={grad_norm_modules['gen_core']['mean']:.4f},max={grad_norm_modules['gen_core']['max']:.4f}) "
            f"board_ebm=(mean={grad_norm_modules['board_ebm']['mean']:.4f},max={grad_norm_modules['board_ebm']['max']:.4f})",
            flush=True,
        )

    if use_wavg and wavg_count > 0:
        with torch.no_grad():
            if args.swa_start > 0.0:
                scale = 1.0 / wavg_count
                for k_, p_ in wavg_params:
                    p_.copy_((wavg_state[k_] * scale).to(p_.dtype))
                print(f"swa (split-global): swapped uniform average of last {wavg_count}/{steps} steps (start step {swa_start_step})", flush=True)
            else:
                denom = 1.0 - (args.ema_decay ** wavg_count)
                for k_, p_ in wavg_params:
                    p_.copy_((wavg_state[k_] / denom).to(p_.dtype))
                print(f"ema (split-global): swapped bias-corrected EMA (decay={args.ema_decay}, steps={wavg_count})", flush=True)

    if args.bn_recal > 0 and not args.freeze_bn and ds is not None and len(tr):
        bns = [m for m in (t2.modules() if args.freeze_trunk else list(t0_net.modules()) + list(net1.modules()) + list(t2.modules())) if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d))]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
        t0_net.train(not args.freeze_trunk)
        trunk.train(not args.freeze_trunk)
        t2.train()
        with torch.no_grad():
            for _ in range(args.bn_recal):
                _split_global_losses_arb(
                    t0_net, trunk, adapter, gen_bundle.post_film, ds, t2_batch(),
                    grad_trunk=False, gctx=t2_gctx, techline_enc=gen_bundle.techline_enc,
                )
        for m in bns:
            m.momentum = bn_mom_restore
        print(f"BatchNorm statistics re-estimated (split-global) over {args.bn_recal} batches", flush=True)

    if args.anchor > 0:
        a = args.anchor
        with torch.no_grad():
            for m, pre in ((net1, ""), (t2, "t2."), (t0_net, "t0."), (gen_bundle, "gen.")):
                sd = m.state_dict()
                for k, v in sd.items():
                    if v.dtype.is_floating_point:
                        v.mul_(1 - a).add_(w0[pre + k], alpha=a)

    # Sync BoardSummarizer spell_enc with t2.spell_enc if no generaling chunks trained board_sum directly
    if not (train_generaling and (len(tr_g1_idx) > 0 or len(tr_bd_idx) > 0)):
        gen_bundle.board_sum.spell_enc.load_state_dict(t2.spell_enc.state_dict(), strict=True)

    bn_crc_after = L._bn_stats_crc(net1, t2, t0_net, gen_bundle)
    if args.freeze_bn:
        assert int(bn_crc_after) == int(bn_crc_before), (
            f"--freeze-bn violated in split-global RL training: bn_stats_crc {bn_crc_before} != {bn_crc_after}"
        )

    final = holdout()
    print("holdout after:", json.dumps(final), flush=True)

    gen_telemetry = _compute_gen_telemetry(r_g1, r_bd) if train_generaling else {}
    if gen_telemetry:
        parts = []
        for k_ in ("p0_n", "p0_win", "p0_sq", "p0_v_g1_bias", "p0_bid_mean", "over_budget_mlbd_pos", "mlbd_regime1_pos"):
            if k_ in gen_telemetry:
                v_ = gen_telemetry[k_]
                parts.append(f"{k_}={v_}" if isinstance(v_, int) else f"{k_}={v_:.4f}")
        print(f"gen_telemetry: {' '.join(parts)}", flush=True)

    fixed_final = None
    if args.fixed_holdout_dir is not None:
        fixed_final = _eval_fixed_holdout()
        print("fixed_holdout after:", json.dumps(fixed_final), flush=True)

    opt_payload = None
    if steps > 0:
        compat_out = dict(opt_compat)
        compat_out["bn_stats_crc"] = int(bn_crc_after)
        opt_payload = {"compat": compat_out, "state_dict": opt.state_dict()}

    meta_out = {
        "arb_roster": True,
        "t0": t0_path or None,
        "t1": args.t1,
        "init": args.init,
        "data": data_dirs,
        "t1_arch": args.t1_arch,
        "arch": args.arch,
        "lview": True,
        "lview_v2": True,
        "norm": _sl.NORM if _sl is not None else "bn",
        "gpool": bool(_sl.GPOOL) if _sl is not None else True,
        "gpool_se": bool(_sl.GPOOL_SE) if _sl is not None else True,
        "hex_planes": bool(hex_planes),
        "t1_rich_head": bool(t1_rich_head),
        "pos_tf": int(pos_tf),
        "vhead_res": bool(vhead_res),
        "kid_move_gather": bool(kid_move_gather),
        "kid_adv": bool(kid_adv),
        "energy_arch": energy_arch,
        "energy_target": L.ENERGY_TARGET["kind"],
        "energy_tau": float(L.ENERGY_TARGET["tau"]),
        "energy_weight": float(args.energy_weight),
        "energy_min_group_visits": int(args.energy_min_group_visits),
        "energy_chunk_kids": int(args.energy_chunk_kids),
        "energy_batch": int(args.energy_batch),
        "energy_strat_top": int(L.ENERGY_TARGET.get("strat_top", 0)),
        "energy_pair_rel": bool(L.ENERGY_TARGET.get("pair_rel", False)),
        "energy_var_l2": float(L.ENERGY_TARGET.get("var_l2", 0.0)),
        "gen_e_var_l2": float(gen_e_var_l2),
        "gen_v_scale": float(gen_v_scale),
        "gen_e_weight": float(gen_e_weight),
        "gen_e_dq_margin": float(gen_e_dq_margin),
        "gen_tw_weight": float(gen_tw_weight),
        "gen_outcome_weight": float(gen_outcome_weight),
        "techline_board_grad_scale": float(techline_board_grad_scale),
        "mlbd_weight": float(mlbd_weight),
        "energy_within_fate_weight": float(L.ENERGY_TARGET.get("within_fate_weight", 0.0)),
        "energy_within_fate_dq": float(L.ENERGY_TARGET.get("within_fate_dq", 0.006)),
        "energy_wf_min_visits": int(L.ENERGY_TARGET.get("within_fate_min_visits", 0)),
        "energy_detach": bool(args.energy_detach),
        "energy_max_gens": int(args.energy_max_gens),
        "outcome_weight": float(args.outcome_weight),
        "outcome_discount": bool(args.outcome_discount),
        "t1_visit_n0": float(args.t1_visit_n0),
        "t1_int_min_visits": int(args.t1_int_min_visits),
        "t2_per_record_norm": bool(args.t2_per_record_norm),
        "t2_stage_weights": list(t2_stage_weights) if t2_stage_weights is not None else None,
        "swa_start": float(args.swa_start),
        "adam_no_decay_1d": bool(args.adam_no_decay_1d),
        "opt_warm_schedule": str(args.opt_warm_schedule),
        "value_loss": str(L.VALUE_LOSS),
        "freeze_bn": bool(args.freeze_bn),
        "hash_holdout": bool(args.hash_holdout),
        "holdout_energy_max": int(args.holdout_energy_max),
        "preset": str(getattr(args, "preset", "s-era")),
        "t1_batch": int(args.t1_batch),
        "batch": int(args.batch),
        "lr": float(args.lr),
        "t1_node": bool(args.t1_node),
        "t1_split_world": True,
        "t1_split_global": True,
        "generaling_enabled": True,
        "train_generaling": bool(train_generaling),
        "gctx_enabled": bool(gctx_enabled),
        "b_max": B_MAX,
        "film_dim": 2 * int(t2.ch),
        "ctx_dim": GEN_CTX_DIM,
        "in_graph_post_film": True,
        "lv_slots": ls,
        "n_global_scalars": ns,
        "per_side_necro": bool(t2.per_side_necro),
        "d_unit": d_unit,
        "d_unit_pad": L.d_unit_pad_for(d_unit),
        "adv_necro_sel": True,
        "spells_enabled": True,
        "num_spells": L.NUM_SPELLS,
        "world_rspell_channels": int(world_rspell_channels),
        "k_pack_v2": bool(k_pack_v2),
        "dur_feat_dim": int(t2.dur_feat_dim),
        "flags_dim": int(t2.flags_dim),
        "trunk_lr_scale": trunk_lr_scale,
        "freeze_trunk": bool(eff_freeze_trunk),
        "freeze_t2_board": bool(freeze_t2_board),
        "bn_stats_crc": int(bn_crc_after),
        "records": int(ds.n) if ds is not None else 0,
        "t1_records": int(len(r1)),
        "generaling_files": gen_files_info,
        "gen_batch_plan": gen_batch_plan,
        "holdout_before": base,
        "holdout": final,
        "fixed_holdout_before": fixed_base,
        "fixed_holdout": fixed_final,
        "average": args.average,
        "steps": steps,
        "train_seconds": time.time() - t0_wall,
    }
    if grad_norm_mean is not None:
        meta_out["grad_norm_mean"] = grad_norm_mean
        meta_out["grad_norm_max"] = grad_norm_max
    if grad_norm_modules is not None:
        meta_out["grad_norm_modules"] = grad_norm_modules
    if gen_telemetry:
        meta_out["gen_telemetry"] = gen_telemetry
    if args.opt_init:
        meta_out["opt_init"] = args.opt_init
        meta_out["opt_warm_loaded"] = bool(opt_warm_loaded)
    if opt_sched_name:
        meta_out["opt_schedule"] = opt_sched_name
    if use_amp:
        meta_out["amp"] = amp_mode

    export_split_global_checkpoint(
        t0_net, trunk, t2, gen_bundle, out_dir,
        pos_value=pos_value, meta_out=meta_out, opt_payload=opt_payload,
        value_prior_tau=args.value_prior_tau, fp16_io=True, k_pack_v2=k_pack_v2,
    )
    final_summary = {
        "holdout": final,
        "records": meta_out["records"],
        "t1_records": meta_out["t1_records"],
        "steps": steps,
        "t1_split_global": True,
        "train_generaling": bool(train_generaling),
    }
    if grad_norm_mean is not None:
        final_summary["grad_norm_mean"] = round(grad_norm_mean, 6)
        final_summary["grad_norm_max"] = round(grad_norm_max, 6)
    print("final", json.dumps(final_summary), flush=True)
    return meta_out


# =============================================================================
# 10. Warm-Start Seed Utility (`gen760` + `g256_stitch` -> `k108 + k_pack_v2 + rw5`)
# =============================================================================
def warm_start_k108_v3_seed(
    board_src_dir,
    gen_spell_src_dir,
    out_dir,
    world_rspell_channels=L.SPELL_WORLD_CHANNELS,
    k_pack_v2=True,
    export_onnx=True,
    fp16_io=True,
    pos_value=False,
):
    """Build a fresh Split-Global Generaling `k108 + k_pack_v2 + world_rspell_channels=5` seed
    checkpoint in `out_dir` (strictly READ-ONLY on source dirs!):

      - Board trunk + T2 Moves/Spawns/Fates/PickNecro/Value/Energy from `board_src_dir`
        (e.g. `data/models/minions/board10/nets/gen760`, widened losslessly `d15/s36/k73/flags6 -> d20/s50/k108/flags8/dur21`,
        or an already-s50/k104 checkpoint).
      - `GenCore` + `BoardEbm` + `PostCacheFiLM` (`gen.pt`) AND spell heads (`spell_enc` 4-ch,
        function-preserving 4->5 `world_spell_enc`, `spell_to_inp`, `spell_gather`, `rdur_proj`,
        `rdur_to_inp`, `ndur_to_inp`, plus spell kid slots `73..104`) from `gen_spell_src_dir`
        (e.g. `data/models/minions/board10_gen_v1/nets/g256_stitch`).
      - New Stage-2 kid slots `104..107` (`PostMoveRepo1`, `PostMoveRepo2`, `PostPortalSwap`,
        `RaiseZombie`) are zero-initialized; `world_spell_enc` channel `1` (`opp_hand`) is zero-initialized.
    """
    import upgrade_to_spells as US
    import minions_steps_learner as SL

    board_src_dir = os.path.abspath(board_src_dir)
    gen_spell_src_dir = os.path.abspath(gen_spell_src_dir)
    out_dir = os.path.abspath(out_dir)
    assert os.path.isdir(board_src_dir), f"missing board_src_dir: {board_src_dir}"
    assert os.path.isdir(gen_spell_src_dir), f"missing gen_spell_src_dir: {gen_spell_src_dir}"
    wch = int(world_rspell_channels)
    assert wch in L.VALID_WORLD_RSPELL_CHANNELS, wch

    # Load read-only source state dicts on CPU
    b_t0_sd = torch.load(os.path.join(board_src_dir, "t0.pt"), map_location="cpu", weights_only=False)
    b_n1_sd = torch.load(os.path.join(board_src_dir, "net.pt"), map_location="cpu", weights_only=False)
    b_t2_sd = torch.load(os.path.join(board_src_dir, "t2.pt"), map_location="cpu", weights_only=False)

    g_t2_sd = torch.load(os.path.join(gen_spell_src_dir, "t2.pt"), map_location="cpu", weights_only=False)
    g_n1_sd = torch.load(os.path.join(gen_spell_src_dir, "net.pt"), map_location="cpu", weights_only=False)
    g_gen_sd = torch.load(os.path.join(gen_spell_src_dir, "gen.pt"), map_location="cpu", weights_only=False)

    with open(os.path.join(board_src_dir, "lattice.json")) as f:
        b_lat = json.load(f)
    with open(os.path.join(gen_spell_src_dir, "lattice.json")) as f:
        g_lat = json.load(f)

    old_d = int(b_lat["d_unit"])
    old_ns = int(b_lat["n_global_scalars"])
    old_ls = int(b_lat["lv_slots"])
    old_fl = int(b_lat.get("flags_dim", L.FLAGS_DIM_LEGACY))
    c_trunk = int(b_lat["c_trunk"])
    c_t2 = int(b_lat.get("c_hs", b_t2_sd["inp.0.weight"].shape[0]))
    n_b1 = sum(1 for k in b_n1_sd if k.startswith("blocks.") and k.endswith(".c1.weight"))
    n_b2 = sum(1 for k in b_t2_sd if k.startswith("blocks.") and k.endswith(".c1.weight"))
    hex_planes = bool(b_lat.get("hex_planes", False))
    rich_head = "head.head.c3.0.weight" in b_n1_sd
    energy_arch = "conv3x3_pool" if any(k.startswith("ehead.c3.") for k in b_t2_sd) else "orig"
    has_gpool = any(".gp." in k for k in b_n1_sd)
    has_gpool_se = any(".se." in k for k in b_n1_sd)
    has_mv_gather = "move_gather.q.weight" in b_t2_sd

    target_d = L.D_UNIT_SPELLS_FULL  # 20
    target_ns = L.N_GLOBAL_SCALARS_S50  # 50
    target_ls = L.LV_SLOTS_SPELLS_K108  # 108
    target_fl = L.FLAGS_DIM_FULL  # 8
    target_dur = L.DUR_FEAT_DIM_FULL  # 21

    prev_gpool, prev_gpool_se, prev_norm = SL.GPOOL, SL.GPOOL_SE, SL.NORM
    SL.GPOOL, SL.GPOOL_SE, SL.NORM = has_gpool, has_gpool_se, "bn"
    try:
        t0_net = L.RosterT0Net(d_unit=target_d).eval()
        net1 = L.PosNetArb(
            c_trunk, n_b1, hex_planes=hex_planes, rich_head=rich_head,
            d_unit=target_d, n_global_scalars=target_ns, per_side_necro=True,
            dur_feat_dim=target_dur, t1_split_world=True, world_rspell_channels=wch,
        ).eval()
        trunk = L.TrunkArb(net1, update_unused_head_bn=False).eval()
        t2 = L.T2NetArb(
            c_trunk, c_t2, n_b2, lview=True, energy_arch=energy_arch,
            kid_move_gather=has_mv_gather, d_unit=target_d, n_global_scalars=target_ns,
            per_side_necro=True, lv_slots=target_ls, dur_feat_dim=target_dur,
            flags_dim=target_fl, world_rspell_channels=wch,
        ).eval()
        gen_bundle = GeneralingBundle(ch_t2=c_t2, trunk_ch=c_trunk, spell_enc_init=t2.spell_enc).eval()
    finally:
        SL.GPOOL, SL.GPOOL_SE, SL.NORM = prev_gpool, prev_gpool_se, prev_norm

    # Step 1: Losslessly widen board_src (t0, net1, t2) to d20/s50/flags8/dur21/k108
    t0_new = {k: v.clone() for k, v in b_t0_sd.items()}
    n1_new = {k: v.clone() for k, v in b_n1_sd.items() if not (k.startswith("spell_enc.") or k.startswith("spell_film."))}
    t2_new = {k: v.clone() for k, v in b_t2_sd.items()}

    if old_d < target_d or old_ns < target_ns or old_fl < target_fl:
        specs = US.build_spells_widen_specs(
            c_trunk, hex_planes,
            old_d_unit=old_d, new_d_unit=target_d,
            old_n_scalars=old_ns, new_n_scalars=target_ns,
            old_lv_slots=old_ls, new_lv_slots=target_ls,
            old_flags_dim=old_fl, new_flags_dim=target_fl,
            old_dur_feat_dim=None if old_ns < target_ns else int(b_lat.get("dur_feat_dim", L.DUR_FEAT_DIM)),
            new_dur_feat_dim=target_dur,
        )
        t0_new["in_proj.weight"] = US.insert_multi_slices(t0_new["in_proj.weight"], 1, specs["t0.in_proj.weight"]["insertions"], use_seed=False)
        n1_new["stem.0.weight"] = US.insert_multi_slices(n1_new["stem.0.weight"], 1, specs["net1.stem.0.weight"]["insertions"], use_seed=False)
        t2_new["inp.0.weight"] = US.insert_multi_slices(t2_new["inp.0.weight"], 1, specs["t2.inp.0.weight"]["insertions"], use_seed=False)
        t2_new["spawn_gather.stat_q.weight"] = US.insert_multi_slices(t2_new["spawn_gather.stat_q.weight"], 0, specs["t2.spawn_gather.stat_q.weight"]["insertions"], use_seed=False)
        t2_new["spawn_gather.stat_b.weight"] = US.insert_multi_slices(t2_new["spawn_gather.stat_b.weight"], 1, specs["t2.spawn_gather.stat_b.weight"]["insertions"], use_seed=False)

    # Function-preserving kid widening old_ls -> target_ls (0..old_ls verbatim, old_ls..108 zero-init)
    t2_new, _ = L.widen_arb_t2_kid_sd(t2_new, target_ls)

    # Step 2: Overlay spell heads from gen_spell_src_dir (keeping board trunk + Moves/Spawns 0..old_ls from board_src)
    if "rdur_proj.weight" in g_n1_sd:
        n1_new["rdur_proj.weight"] = g_n1_sd["rdur_proj.weight"].clone()
    else:
        n1_new["rdur_proj.weight"] = torch.zeros_like(net1.rdur_proj.weight)

    for k, v in g_t2_sd.items():
        if k.startswith(("spell_enc.", "spell_to_inp.", "spell_gather.", "rdur_to_inp.", "ndur_to_inp.")):
            t2_new[k] = v.clone()
    # Overlay spell kid slots [old_ls .. min(g_ls, 104)] from gen_spell_src_dir, leaving 104..108 strictly zero-init!
    g_ls = int(g_t2_sd["kid.weight"].shape[0] // 2)
    sp_hi = min(g_ls, L.LV_SLOTS_SPELLS_K104)
    if old_ls < sp_hi:
        t2_new["kid.weight"][old_ls:sp_hi] = g_t2_sd["kid.weight"][old_ls:sp_hi].clone()
        t2_new["kid.weight"][target_ls + old_ls : target_ls + sp_hi] = g_t2_sd["kid.weight"][g_ls + old_ls : g_ls + sp_hi].clone()
        t2_new["kid.bias"][old_ls:sp_hi] = g_t2_sd["kid.bias"][old_ls:sp_hi].clone()
        t2_new["kid.bias"][target_ls + old_ls : target_ls + sp_hi] = g_t2_sd["kid.bias"][g_ls + old_ls : g_ls + sp_hi].clone()

    # Exact function-preserving 4->5 transfer into world_spell_enc when world_rspell_channels == 5
    if wch == L.SPELL_WORLD_CHANNELS:
        w45 = L.widen_spell_encoder_sd_4_to_5(t2_new, src_prefix="spell_enc.", dst_prefix="world_spell_enc.")
        t2_new.update(w45)

    t0_net.load_state_dict(t0_new, strict=True)
    net1.load_state_dict(n1_new, strict=True)
    t2.load_state_dict(t2_new, strict=True)
    gen_bundle.load_state_dict(g_gen_sd, strict=True)

    meta_out = {
        "arb_roster": True,
        "t1_split_world": True,
        "t1_split_global": True,
        "generaling_enabled": True,
        "b_max": B_MAX,
        "film_dim": 2 * c_t2,
        "ctx_dim": GEN_CTX_DIM,
        "in_graph_post_film": True,
        "lv_slots": target_ls,
        "n_global_scalars": target_ns,
        "per_side_necro": True,
        "d_unit": target_d,
        "d_unit_pad": L.d_unit_pad_for(target_d),
        "dur_feat_dim": target_dur,
        "flags_dim": target_fl,
        "spells_enabled": True,
        "adv_necro_sel": True,
        "num_spells": L.NUM_SPELLS,
        "world_rspell_channels": wch,
        "k_pack_v2": bool(k_pack_v2),
        "t1_node": not bool(pos_value),
        "warm_start_seed": {
            "board_src": board_src_dir,
            "gen_spell_src": gen_spell_src_dir,
            "old_board_schema": {"d_unit": old_d, "n_global_scalars": old_ns, "lv_slots": old_ls, "flags_dim": old_fl},
            "gen_spell_lv_slots": g_ls,
        },
        "bn_stats_crc": int(L._bn_stats_crc(net1, t2, t0_net, gen_bundle)),
    }

    if export_onnx:
        lat_json = export_split_global_checkpoint(
            t0_net, trunk, t2, gen_bundle, out_dir,
            pos_value=pos_value, meta_out=meta_out, fp16_io=fp16_io, k_pack_v2=k_pack_v2,
        )
    else:
        os.makedirs(out_dir, exist_ok=True)
        torch.save(t0_net.state_dict(), os.path.join(out_dir, "t0.pt"))
        torch.save(net1.state_dict(), os.path.join(out_dir, "net.pt"))
        torch.save(t2.state_dict(), os.path.join(out_dir, "t2.pt"))
        torch.save(gen_bundle.state_dict(), os.path.join(out_dir, "gen.pt"))
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta_out, f, indent=1)
        lat_json = None

    return {
        "t0": t0_net,
        "trunk": trunk,
        "t2": t2,
        "gen_bundle": gen_bundle,
        "lattice_json": lat_json,
        "meta": meta_out,
    }
