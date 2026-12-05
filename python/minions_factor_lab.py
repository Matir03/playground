#!/usr/bin/env python3
"""Offline Shared Hidden State / Latent-Factor Sibling Model Lab (`python/minions_factor_lab.py`).

Trains, calibrates, and strictly evaluates a low-rank latent-factor + discrete Core (`FC`)
sibling repricing head on top of frozen `PosNet` / `T2Net` features from `MLTE` (`t1e`) shards.

Generative model for sibling turns c = 1..M at root position s:
    g(V_c*) = g(v0_c) + b_c [+ lam_E * z_C(E_c)] + eta_{s,root} + eta_{s,core(c)} + w_c^T theta_s + delta_c
    g(Q_c)  = g(V_c*) + beta(n_c) + eps_c,    eps_c ~ N(0, tau^2(n_c))
with canonical gauge theta_s ~ N(0, I_d), eta_{s,core} ~ N(0, sigma_core^2),
eta_{s,root} ~ N(0, sigma_root^2), and idiosyncratic tail delta_c in:
  - `gauss`:     delta_c ~ N(0, s_c^2)
  - `student_t`: delta_c ~ t_nu(0, s_c^2) (per-child scale mixture via exact EM/IRLS)
  - `mixture`:   delta_c ~ (1 - p_c) N(0, s_c^2) + p_c N(-mu_b, S_b^2) (left-skewed blunder mixture)

Features (`--feat-mode`):
  - `t2_y` (default): exact `T2Net` body output `y [96, 7, 7]` fed into `ehead` (0 extra trunk/T2 evals,
    < 0.2% GPU FLOPs overhead at live inference).
  - `pos_pair`:       `(trunk(s), rot180(trunk(s_c))) [192, 7, 7]` using frozen `PosNet` trunk on
    reconstructed post-turn child states `s_c`.

Usage examples:
  # Run all CPU unit tests (including 20-root real gen1468/t1e smoke run):
  CUDA_VISIBLE_DEVICES="" python python/minions_factor_lab.py --run-tests \\
      --model-dir /path/to/nets/gen1469 --smoke-data /path/to/data/gen1468

  # Extract reusable GPU/CPU feature cache (fast 1-3 min hyperparameter sweeps):
  python python/minions_factor_lab.py extract \\
      --model-dir data/models/minions/lattice537/nets/gen1469 \\
      --data data/models/minions/lattice537/data/gen1461 ... \\
      --out /tmp/factor_train_cache.pt --max-roots-per-gen 1000 --min-kid-visits 4

  # Train + evaluate strictly out-of-sample on held-out gen1469:
  python python/minions_factor_lab.py train \\
      --train-cache /tmp/factor_train_cache.pt \\
      --val-cache /tmp/factor_val1469_cache.pt \\
      --transform logit --tail mixture --dim 4 --core-etf --root-etf \\
      --loo-weight 0.2 --epochs 12 --dump-cases /tmp/factor_cases.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow running from repo root or python/ directory.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import minions_lattice_learner as L
import minions_steps_learner as SL

assert SL.SPARSE_PLANES == 26 and L.POS_PLANES == 14, (
    f"minions_factor_lab.py expects SPARSE_PLANES=26, POS_PLANES=14; got ({SL.SPARSE_PLANES}, {L.POS_PLANES})"
)


# ---------------------------------------------------------------------------
# 7x7 / NxN hex geometry & exact F / FC / FM Core extraction from MLTE active
# ---------------------------------------------------------------------------

def _build_hex_neighbors(n: int = 7) -> List[List[int]]:
    """Hex neighbor indices matching `crates/games/minions/src/map.rs`:
    W(-1,0), NW(-1,+1), NE(0,+1), E(+1,0), SE(+1,-1), SW(0,-1)."""
    dirs = [(-1, 0), (-1, 1), (0, 1), (1, 0), (1, -1), (0, -1)]
    neigh: List[List[int]] = []
    for cell in range(n * n):
        y, x = divmod(cell, n)
        ns = []
        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            if 0 <= nx < n and 0 <= ny < n:
                ns.append(ny * n + nx)
        neigh.append(ns)
    return neigh


HEX_NEIGH_7 = _build_hex_neighbors(7)


def _dilate_mask(mask: int, neigh: List[List[int]] = HEX_NEIGH_7) -> int:
    out = 0
    m = mask
    while m:
        lsb = m & -m
        c = lsb.bit_length() - 1
        m ^= lsb
        for nb in neigh[c]:
            out |= 1 << nb
    return out


def extract_core_keys_for_group(
    active: np.ndarray,
    n_active: np.ndarray,
    mode: str = "fc",
    n_board: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract contiguous integer `(core_id, f_id)` arrays for a root's children.

    `lview` planes (`crates/games/minions/src/lview.rs`):
      - 13..16: decided enemy fates (13=stay, 14=killed, 15=unsummoned)
      - 17..23: final friendly units (unit 0..5) at destination or spawn cell
      - 23:     spawned marker
    Modes:
      - `f`:  exact enemy Fates (`13..16`)
      - `fc`: Fates + non-spawn final friendly units in `dilate(removed_enemies)`
              (every Minions unit has attack range 1, so combat participants land in `dilate(removal)`)
      - `fm`: Fates + all non-spawn final friendly unit placements
    """
    cells = n_board * n_board
    neigh = HEX_NEIGH_7 if n_board == 7 else _build_hex_neighbors(n_board)
    m = len(n_active)
    f_map: Dict[tuple, int] = {}
    c_map: Dict[tuple, int] = {}
    f_ids = np.empty(m, dtype=np.int32)
    c_ids = np.empty(m, dtype=np.int32)

    for i in range(m):
        na = int(n_active[i])
        row = active[i, :na]
        fates: List[int] = []
        removal = 0
        spawned = 0
        finals: List[Tuple[int, int]] = []
        for raw_idx in row:
            idx = int(raw_idx)
            p = idx // cells
            if 13 <= p < 16:
                fates.append(idx)
                if p >= 14:
                    removal |= 1 << (idx - p * cells)
            elif p == 23:
                spawned |= 1 << (idx - 23 * cells)
            elif 17 <= p < 23:
                finals.append((p - 17, idx - p * cells))
        fates.sort()
        fkey = tuple(fates)
        fid = f_map.get(fkey)
        if fid is None:
            fid = len(f_map)
            f_map[fkey] = fid
        f_ids[i] = fid

        if mode == "f" or (mode == "fc" and removal == 0):
            ckey = (fkey, ())
        elif mode == "fm":
            ns = tuple(sorted((u, c) for u, c in finals if not ((spawned >> c) & 1)))
            ckey = (fkey, ns)
        elif mode == "fc":
            zone = _dilate_mask(removal, neigh)
            cf = tuple(
                sorted(
                    (u, c)
                    for u, c in finals
                    if (not ((spawned >> c) & 1)) and ((zone >> c) & 1)
                )
            )
            ckey = (fkey, cf)
        else:
            raise ValueError(f"Unknown core_mode: {mode}")

        cid = c_map.get(ckey)
        if cid is None:
            cid = len(c_map)
            c_map[ckey] = cid
        c_ids[i] = cid

    return c_ids, f_ids


def compute_core_energy_z(e_vals: np.ndarray, core_ids: np.ndarray) -> np.ndarray:
    """Within-Core z-score `z_C(E_c)` matching `tier1.rs:2697-2748`:
      - Core count `c >= 3`: `(e - mu_c) / sd_c` if `sd_c >= 1e-6`, else `0.0` (no cross-Core leakage).
      - Core count `c < 3`:  root fallback `(e - root_mu) / root_sd` if `root_sd >= 1e-6`, else `0.0`.
    """
    e = e_vals.astype(np.float64)
    n = len(e)
    z = np.zeros(n, dtype=np.float32)
    if n < 2:
        return z
    root_mu = float(e.mean())
    root_sd = float(e.std())
    n_cores = int(core_ids.max()) + 1 if n > 0 else 0
    cnts = np.bincount(core_ids, minlength=n_cores)
    sums = np.bincount(core_ids, weights=e, minlength=n_cores)
    sq_sums = np.bincount(core_ids, weights=e * e, minlength=n_cores)
    for g in range(n_cores):
        c = int(cnts[g])
        if c == 0:
            continue
        mask = core_ids == g
        if c >= 3:
            mu = sums[g] / c
            var = max(sq_sums[g] / c - mu * mu, 0.0)
            sd = math.sqrt(var)
            if sd >= 1e-6 and math.isfinite(sd):
                z[mask] = ((e[mask] - mu) / sd).astype(np.float32)
            # else: 0.0 (avoid leaking cross-Core fallback when >= 3 identical energies)
        elif root_sd >= 1e-6 and math.isfinite(root_sd):
            z[mask] = ((e[mask] - root_mu) / root_sd).astype(np.float32)
    return z


# ---------------------------------------------------------------------------
# Value transforms (v, logit, probit) & visit-count drift / noise model
# ---------------------------------------------------------------------------

class ValueTransform:
    """Invertible value transform g: (0, 1) -> R with safe clamping."""

    def __init__(self, kind: str = "logit", clip_eps: float = 0.01):
        if kind not in ("v", "logit", "probit"):
            raise ValueError(f"Unknown transform: {kind}")
        self.kind = kind
        self.clip_eps = float(clip_eps)

    @property
    def mid_jacobian(self) -> float:
        """dg/dv at v = 0.5: 1.0 (v), 4.0 (logit), sqrt(2*pi) ~ 2.5066 (probit)."""
        if self.kind == "v":
            return 1.0
        if self.kind == "logit":
            return 4.0
        return math.sqrt(2.0 * math.pi)

    def default_scales(self) -> Dict[str, float]:
        """Transform-scaled defaults anchored to @factor-calib (#445) live dc=4 logit calibration."""
        s = self.mid_jacobian / 4.0
        return {
            "init_s": 0.060 * s,
            "s_min": 0.015 * s,
            "s_max": 1.500 * s,
            "sigma_obs": 0.179 * s,
            "sigma_core": 0.070 * s,
            "sigma_fates": 0.060 * s,
            "sigma_root": 0.150 * s,
            "mu_b": 0.450 * s,
            "sb": 0.550 * s,
            "sb_min": 0.450 * s,
            "energy_lam": 0.032 * s,
        }

    def fwd_torch(self, v: torch.Tensor) -> torch.Tensor:
        vc = v.clamp(self.clip_eps, 1.0 - self.clip_eps)
        if self.kind == "v":
            return vc
        if self.kind == "logit":
            return torch.logit(vc)
        return math.sqrt(2.0) * torch.erfinv(2.0 * vc - 1.0)

    def inv_torch(self, y: torch.Tensor) -> torch.Tensor:
        if self.kind == "v":
            return y.clamp(0.0, 1.0)
        if self.kind == "logit":
            return torch.sigmoid(y)
        return 0.5 * (1.0 + torch.erf(y / math.sqrt(2.0)))

    def fwd_np(self, v: np.ndarray) -> np.ndarray:
        return self.fwd_torch(torch.from_numpy(np.asarray(v, dtype=np.float32))).numpy()

    def inv_np(self, y: np.ndarray) -> np.ndarray:
        return self.inv_torch(torch.from_numpy(np.asarray(y, dtype=np.float32))).numpy()


@dataclass
class DriftNoiseConfig:
    """Visit-count drift beta(n) and observation noise variance tau^2(n).

    beta(n) = beta0 + beta1 * ln(max(n, 1)) + beta2 / max(n - 1, 1)^gamma_b
    tau^2(n) = sigma_obs^2 / max(n - 1, 1)^tau_gamma   (for n >= 2; +inf for n <= 1)
    """
    beta0: float = 0.0
    beta1: float = 0.0
    beta2: float = 0.0
    gamma_b: float = 0.5
    sigma_obs: float = 0.179
    tau_gamma: float = 0.534
    drift_table: Optional[List[Tuple[float, float]]] = None  # sorted [(n_knot, beta_val), ...]

    @staticmethod
    def parse_drift_spec(spec: str) -> Tuple[float, float, float, float]:
        parts = [float(x.strip()) for x in spec.split(",") if x.strip()]
        if len(parts) == 0:
            return 0.0, 0.0, 0.0, 0.5
        if len(parts) == 1:
            return parts[0], 0.0, 0.0, 0.5
        if len(parts) == 2:
            return parts[0], parts[1], 0.0, 0.5
        if len(parts) == 3:
            return parts[0], parts[1], parts[2], 0.5
        return parts[0], parts[1], parts[2], parts[3]

    def beta_torch(self, n: torch.Tensor) -> torch.Tensor:
        nf = n.float().clamp(min=1.0)
        if self.drift_table:
            knots = torch.tensor([k for k, _ in self.drift_table], device=n.device, dtype=torch.float32)
            vals = torch.tensor([v for _, v in self.drift_table], device=n.device, dtype=torch.float32)
            # Log-linear interpolation on visit counts
            lx = torch.log(nf)
            lk = torch.log(knots.clamp(min=1.0))
            idx = torch.searchsorted(lk, lx).clamp(1, len(knots) - 1)
            x0, x1 = lk[idx - 1], lk[idx]
            y0, y1 = vals[idx - 1], vals[idx]
            t = ((lx - x0) / (x1 - x0).clamp(min=1e-6)).clamp(0.0, 1.0)
            return y0 + t * (y1 - y0)
        m = (nf - 1.0).clamp(min=1.0)
        out = torch.full_like(nf, self.beta0)
        if self.beta1 != 0.0:
            out = out + self.beta1 * torch.log(nf)
        if self.beta2 != 0.0:
            out = out + self.beta2 * torch.pow(m, -self.gamma_b)
        return out

    def tau2_torch(self, n: torch.Tensor) -> torch.Tensor:
        nf = n.float()
        m = (nf - 1.0).clamp(min=1.0)
        finite_tau2 = (self.sigma_obs ** 2) * torch.pow(m, -self.tau_gamma)
        return torch.where(nf <= 1.0, torch.full_like(finite_tau2, float("inf")), finite_tau2)


# ---------------------------------------------------------------------------
# Exact 2-Level Woodbury Solver (Gauss / Student-t / Left-Skewed Mixture)
# ---------------------------------------------------------------------------

def _apply_block_core_inv(
    v: torch.Tensor,
    d_inv: torch.Tensor,
    core_id: Optional[torch.Tensor],
    sigma_core2: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact A^{-1} v, diag(A^{-1}), and ln det(A) for A = D + sigma_core^2 Z Z^T.

    Args:
        v:           [M, K] or [M] tensor
        d_inv:       [M] tensor of 1 / d_c
        core_id:     [M] int64 tensor in 0..G-1 (or None)
        sigma_core2: scalar tensor >= 0 (or None)

    Returns:
        A_inv_v:   same shape as v
        A_inv_dig: [M] diagonal entries (A^{-1})_{cc}
        logdet_A:  scalar ln det(A) = sum ln d_c + sum_g ln(1 + sigma_core^2 S_g)
    """
    logdet_d = -torch.log(d_inv.clamp(min=1e-30)).sum()
    if core_id is None or sigma_core2 is None or float(sigma_core2.detach()) <= 0.0:
        if v.ndim == 1:
            return d_inv * v, d_inv, logdet_d
        return d_inv[:, None] * v, d_inv, logdet_d

    n_cores = int(core_id.max().item()) + 1
    s_g = torch.zeros(n_cores, device=v.device, dtype=v.dtype)
    s_g.index_add_(0, core_id, d_inv)
    denom_g = 1.0 + sigma_core2 * s_g
    omega_g = sigma_core2 / denom_g  # [G]
    logdet_A = logdet_d + torch.log(denom_g).sum()
    a_inv_diag = d_inv * (1.0 - d_inv * omega_g[core_id])

    if v.ndim == 1:
        dv = d_inv * v
        sum_g = torch.zeros(n_cores, device=v.device, dtype=v.dtype)
        sum_g.index_add_(0, core_id, dv)
        return dv - d_inv * (omega_g[core_id] * sum_g[core_id]), a_inv_diag, logdet_A

    dv = d_inv[:, None] * v
    sum_g = torch.zeros((n_cores, v.shape[1]), device=v.device, dtype=v.dtype)
    sum_g.index_add_(0, core_id, dv)
    out = dv - d_inv[:, None] * (omega_g[core_id, None] * sum_g[core_id])
    return out, a_inv_diag, logdet_A


def _augment_W_with_root(
    W: torch.Tensor,
    sigma_root: Optional[torch.Tensor],
) -> torch.Tensor:
    """Optionally prepend a 0-param Root factor column [sigma_root, ..., sigma_root]^T to W."""
    if sigma_root is None or float(sigma_root.detach()) <= 0.0:
        return W
    col = sigma_root.to(device=W.device, dtype=W.dtype).expand(W.shape[0], 1)
    return torch.cat([col, W], dim=1)


@dataclass
class WoodburyResult:
    nll_sum: torch.Tensor
    nll_mean: torch.Tensor
    theta_hat: torch.Tensor       # [d_aug] (first entry is root factor if sigma_root > 0)
    eta_core: Optional[torch.Tensor]  # [G] or None
    f_hat: torch.Tensor           # [M] in-sample factor mean W_aug @ theta_hat + eta_core[core]
    e_hat_loo: torch.Tensor       # [M] exact leave-one-out prediction (zero self-leakage!)
    v_loo: torch.Tensor           # [M] exact leave-one-out predictive variance 1 / Q_cc
    weights: torch.Tensor         # [M] reliability weight (1 for gauss, u_c for t, 1-gamma_c for mix)
    gamma_blunder: torch.Tensor   # [M] posterior blunder prob (0 for gauss, ~1-u_c/(nu+1) for t, exact gamma for mix)
    logdet_H: torch.Tensor        # scalar ln det(C) + sum_g ln(1 + sigma_core^2 S_g)


def _prior_prec_diag(
    d_aug: int,
    has_root: bool,
    prior_scale: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Diagonal prior precision for W_aug: `1.0` on the Root ETF column (unscaled)
    and `prior_scale` strictly on the `d` neural columns (#461 P2)."""
    diag = torch.full((d_aug,), float(prior_scale), device=device, dtype=dtype)
    if has_root and d_aug > 0:
        diag[0] = 1.0
    return diag


def woodbury_gauss_root(
    e: torch.Tensor,
    W: torch.Tensor,
    d: torch.Tensor,
    core_id: Optional[torch.Tensor] = None,
    sigma_core: Optional[torch.Tensor] = None,
    sigma_root: Optional[torch.Tensor] = None,
    prior_scale: float = 1.0,
) -> WoodburyResult:
    """Exact Gaussian Woodbury marginal NLL, posterior (theta_hat, eta_core), and exact LOO.

    Model: e ~ N(0, Sigma) with
      Sigma = diag(d) + sigma_core^2 Z Z^T + sigma_root^2 1 1^T + (1/prior_scale) W W^T.
    Cost: O(M d^2 + d^3), ZERO M x M matrix allocation, ZERO extra Cholesky solves for LOO!
    """
    m = e.shape[0]
    dtype = e.dtype
    dev = e.device
    d_safe = d.clamp(min=1e-8)
    d_inv = 1.0 / d_safe
    sc2 = (sigma_core * sigma_core).to(device=dev, dtype=dtype) if (sigma_core is not None and float(sigma_core.detach()) > 0.0) else None
    has_root = sigma_root is not None and float(sigma_root.detach()) > 0.0
    W_aug = _augment_W_with_root(W, sigma_root)
    d_aug = W_aug.shape[1]

    # Step 1: exact A^{-1} e and A^{-1} W_aug where A = diag(d) + sigma_core^2 Z Z^T
    A_inv_e, A_inv_diag, logdet_A = _apply_block_core_inv(e, d_inv, core_id, sc2)
    if d_aug > 0:
        U, _, _ = _apply_block_core_inv(W_aug, d_inv, core_id, sc2)  # [M, d_aug]
        eye = torch.eye(d_aug, device=dev, dtype=dtype)
        p_diag = _prior_prec_diag(d_aug, has_root, prior_scale, dev, dtype)
        # C = diag(p_diag) + W_aug^T A^{-1} W_aug
        C = torch.diag(p_diag) + W_aug.transpose(0, 1) @ U
        # Small jitter only if needed for numerical safety
        L_chol = torch.linalg.cholesky(C + 1e-7 * eye)
        h = U.transpose(0, 1) @ e  # [d_aug] = W_aug^T A^{-1} e
        # Solve C theta_hat = h
        theta_hat = torch.cholesky_solve(h[:, None], L_chol).squeeze(1)
        logdet_C = 2.0 * torch.log(torch.diagonal(L_chol)).sum() - torch.log(p_diag).sum()
        quad = (e * A_inv_e).sum() - (h * theta_hat).sum()
        # Q e = A^{-1} e - U theta_hat
        Qe = A_inv_e - U @ theta_hat
        # Q_cc = (A^{-1})_cc - U_c^T C^{-1} U_c = (A^{-1})_cc - ||L^{-1} U_c||^2
        V_sol = torch.linalg.solve_triangular(L_chol, U.transpose(0, 1), upper=False)  # [d_aug, M]
        Q_diag = (A_inv_diag - (V_sol * V_sol).sum(dim=0)).clamp(min=1e-8)
        w_theta = W_aug @ theta_hat
    else:
        theta_hat = torch.zeros(0, device=dev, dtype=dtype)
        logdet_C = torch.zeros((), device=dev, dtype=dtype)
        quad = (e * A_inv_e).sum()
        Qe = A_inv_e
        Q_diag = A_inv_diag.clamp(min=1e-8)
        w_theta = torch.zeros_like(e)

    # Posterior Core mean eta_g = omega_g * sum_{c in g} d_c^{-1} (e_c - w_c^T theta_hat)
    if core_id is not None and sc2 is not None:
        n_cores = int(core_id.max().item()) + 1
        s_g = torch.zeros(n_cores, device=dev, dtype=dtype)
        s_g.index_add_(0, core_id, d_inv)
        denom_g = 1.0 + sc2 * s_g
        omega_g = sc2 / denom_g
        r_g = torch.zeros(n_cores, device=dev, dtype=dtype)
        r_g.index_add_(0, core_id, d_inv * (e - w_theta))
        eta_core = omega_g * r_g
        f_hat = w_theta + eta_core[core_id]
        logdet_core = torch.log(denom_g).sum()
    else:
        eta_core = None
        f_hat = w_theta
        logdet_core = torch.zeros((), device=dev, dtype=dtype)

    logdet_Sigma = logdet_A + logdet_C
    nll_sum = 0.5 * (logdet_Sigma + quad + m * math.log(2.0 * math.pi))
    nll_mean = nll_sum / max(m, 1)

    # Exact closed-form LOO (Gaussian GP identity, zero self-leakage!)
    e_hat_loo = e - Qe / Q_diag
    v_loo = 1.0 / Q_diag

    return WoodburyResult(
        nll_sum=nll_sum,
        nll_mean=nll_mean,
        theta_hat=theta_hat,
        eta_core=eta_core,
        f_hat=f_hat,
        e_hat_loo=e_hat_loo,
        v_loo=v_loo,
        weights=torch.ones(m, device=dev, dtype=dtype),
        gamma_blunder=torch.zeros(m, device=dev, dtype=dtype),
        logdet_H=logdet_C + logdet_core,
    )


def woodbury_student_t_root(
    e: torch.Tensor,
    W: torch.Tensor,
    d0: torch.Tensor,
    nu: float = 3.5,
    core_id: Optional[torch.Tensor] = None,
    sigma_core: Optional[torch.Tensor] = None,
    sigma_root: Optional[torch.Tensor] = None,
    prior_scale: float = 1.0,
    em_steps: int = 8,
    tol: float = 1e-5,
    median_init: bool = False,
    singleton_core_marg: bool = False,
) -> WoodburyResult:
    """Per-child scale-mixture Student-t latent-factor inference & Laplace-surrogate marginal NLL.

    e_c | theta_s, eta_s ~ t_nu(w_c^T theta_s + eta_{s,g_c}, d0_c)
    where d0_c = s_c^2 + tau_c^2.

    EM/IRLS inner loop iterates u_c = (nu + 1) / (nu + r_c^2 / denom_c) with early-exit
    convergence check (`tol`), so single-child blunders get u_c -> 0 automatically via
    Bayes' rule while collective multi-sibling shifts keep u_c ~ 1 and move theta_hat cleanly.
    `logdet_H` uses the positive-definite IRLS/EM variational-Fisher curvature surrogate
    (never turns negative past |r| > sqrt(nu * d0)). As nu -> inf, converges exactly to
    `woodbury_gauss_root`.

    When `singleton_core_marg=True` and >= 2 Cores are observed, children in singleton
    Cores (m_g == 1) use marginal denominator `d0_c + sigma_core^2` in `u_c` so a crashing
    1-visit Core isn't falsely dismissed as an intra-Core child blunder (#453).
    """
    m = e.shape[0]
    dtype = e.dtype
    dev = e.device
    d0_safe = d0.clamp(min=1e-8)

    # Inner EM / IRLS steps under no_grad to locate the converged Bayes mode cleanly
    with torch.no_grad():
        e_d = e.detach()
        W_d = W.detach()
        d0_d = d0_safe.detach()
        sc_d = sigma_core.detach() if sigma_core is not None else None
        sr_d = sigma_root.detach() if sigma_root is not None else None

        denom_d = d0_d
        if singleton_core_marg and core_id is not None and sc_d is not None and float(sc_d) > 0.0:
            n_cores = int(core_id.max().item()) + 1
            cnts = torch.bincount(core_id, minlength=n_cores)
            if int((cnts > 0).sum().item()) >= 2:
                is_single = cnts[core_id] == 1
                if is_single.any():
                    denom_d = torch.where(is_single, d0_d + sc_d * sc_d, d0_d)

        if median_init and m >= 2 and W_d.shape[1] == 0 and sr_d is not None and float(sr_d) > 0.0:
            r0 = e_d - torch.median(e_d)
            u = (nu + 1.0) / (nu + (r0 * r0) / denom_d)
        else:
            u = torch.ones(m, device=dev, dtype=dtype)

        prev_theta: Optional[torch.Tensor] = None
        prev_eta: Optional[torch.Tensor] = None
        for _ in range(max(em_steps, 1)):
            d_eff = d0_d / u.clamp(min=1e-4)
            res_it = woodbury_gauss_root(e_d, W_d, d_eff, core_id, sc_d, sr_d, prior_scale)
            r = e_d - res_it.f_hat
            u = (nu + 1.0) / (nu + (r * r) / denom_d)
            if prev_theta is not None:
                th_diff = float((res_it.theta_hat - prev_theta).abs().max().item()) if res_it.theta_hat.numel() > 0 else 0.0
                et_diff = (
                    float((res_it.eta_core - prev_eta).abs().max().item())
                    if (res_it.eta_core is not None and prev_eta is not None and res_it.eta_core.numel() > 0)
                    else 0.0
                )
                if max(th_diff, et_diff) < tol:
                    break
            prev_theta = res_it.theta_hat
            prev_eta = res_it.eta_core

    # Final differentiable Woodbury solve at converged IRLS weights u
    d_eff = d0_safe / u.clamp(min=1e-4)
    res = woodbury_gauss_root(e, W, d_eff, core_id, sigma_core, sigma_root, prior_scale)
    r = e - res.f_hat

    # Student-t log-likelihood per child + Gaussian prior + PD variational-Fisher Laplace log-det
    c_t = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(math.pi * nu)
    log_p_e = (c_t - 0.5 * torch.log(d0_safe) - 0.5 * (nu + 1.0) * torch.log1p((r * r) / (nu * d0_safe))).sum()
    has_root = sigma_root is not None and float(sigma_root.detach()) > 0.0
    p_diag = _prior_prec_diag(res.theta_hat.shape[0], has_root, prior_scale, dev, dtype)
    prior_pen = 0.5 * (p_diag * res.theta_hat * res.theta_hat).sum()
    if res.eta_core is not None and sigma_core is not None and float(sigma_core.detach()) > 0.0:
        prior_pen = prior_pen + 0.5 * (res.eta_core * res.eta_core).sum() / (sigma_core * sigma_core)
    nll_sum = -log_p_e + prior_pen + 0.5 * res.logdet_H
    nll_mean = nll_sum / max(m, 1)

    # Normalized outlier indicator in [0, 1] for diagnostics (0 = healthy, -> 1 = extreme outlier)
    outlier_prob = (1.0 - (u / ((nu + 1.0) / nu)).clamp(0.0, 1.0)).detach()
    return WoodburyResult(
        nll_sum=nll_sum,
        nll_mean=nll_mean,
        theta_hat=res.theta_hat,
        eta_core=res.eta_core,
        f_hat=res.f_hat,
        e_hat_loo=res.e_hat_loo,
        v_loo=res.v_loo,
        weights=u.detach(),
        gamma_blunder=outlier_prob,
        logdet_H=res.logdet_H,
    )


def woodbury_mixture_root(
    e: torch.Tensor,
    W: torch.Tensor,
    s2: torch.Tensor,
    tau2: torch.Tensor,
    logit_p: torch.Tensor,
    mu_b: torch.Tensor,
    sb: torch.Tensor,
    core_id: Optional[torch.Tensor] = None,
    sigma_core: Optional[torch.Tensor] = None,
    sigma_root: Optional[torch.Tensor] = None,
    prior_scale: float = 1.0,
    em_steps: int = 8,
    tol: float = 1e-5,
    left_only: bool = False,
) -> WoodburyResult:
    """Left-skewed 2-component Normal + Blunder mixture via converged EM inner loop.

    delta_c ~ (1 - p_c) N(0, s_c^2) + p_c N(-mu_b, S_b^2)
    e_c | theta_s, eta_s ~ (1 - p_c) N(f_c, d0_c) + p_c N(f_c - mu_b, d1_c)
    where d0_c = s_c^2 + tau_c^2, d1_c = S_b^2 + tau_c^2.

    Exact E-step computes posterior blunder prob gamma_c = P(blunder | r_c).
    Exact M-step solves Woodbury with mixture precision lam_c = (1-gamma_c)/d0_c + gamma_c/d1_c
    and blunder-mean-adjusted target e_eff_c = e_c + ((gamma_c / d1_c) / lam_c) * mu_b.
    When `left_only=True` (#482/#484/#485): gate blunder responsibility strictly to negative
    residuals (`gamma_c = 0` when `r_c >= 0`) and use pure variance inflation (`e_eff_c = e_c`,
    zero `+mu_b` mean addback) so positive tactical gems are never flagged or flipped.
    `logdet_H` uses the positive-definite EM-weighted curvature surrogate. As p_c -> 0, reduces
    identically to `woodbury_gauss_root`.
    """
    m = e.shape[0]
    dtype = e.dtype
    dev = e.device
    d0 = (s2 + tau2).clamp(min=1e-8)
    d1 = (sb * sb + tau2).clamp(min=1e-8)
    if logit_p.ndim == 0:
        logit_p_v = logit_p.expand(m)
    else:
        logit_p_v = logit_p
    log_p = F.logsigmoid(logit_p_v)
    log_1mp = F.logsigmoid(-logit_p_v)
    p = torch.sigmoid(logit_p_v)

    half_log2pi = 0.5 * math.log(2.0 * math.pi)
    gamma = torch.zeros(m, device=dev, dtype=dtype) if left_only else p.detach().clone()

    # Exact EM inner loop with early-exit convergence check (no artificial hard thresholds!)
    with torch.no_grad():
        e_d = e.detach()
        W_d = W.detach()
        d0_d = d0.detach()
        d1_d = d1.detach()
        lp_d = log_p.detach()
        l1mp_d = log_1mp.detach()
        mub_d = mu_b.detach()
        sc_d = sigma_core.detach() if sigma_core is not None else None
        sr_d = sigma_root.detach() if sigma_root is not None else None

        prev_theta: Optional[torch.Tensor] = None
        prev_eta: Optional[torch.Tensor] = None
        for _ in range(max(em_steps, 1)):
            lam0 = (1.0 - gamma) / d0_d
            lam1 = gamma / d1_d
            lam_eff = (lam0 + lam1).clamp(min=1e-8)
            d_eff = 1.0 / lam_eff
            e_eff = e_d if left_only else (e_d + (lam1 / lam_eff) * mub_d)
            res_it = woodbury_gauss_root(e_eff, W_d, d_eff, core_id, sc_d, sr_d, prior_scale)
            r = e_d - res_it.f_hat
            l0 = l1mp_d - half_log2pi - 0.5 * torch.log(d0_d) - 0.5 * (r * r) / d0_d
            l1 = lp_d - half_log2pi - 0.5 * torch.log(d1_d) - 0.5 * ((r + mub_d) ** 2) / d1_d
            gamma_raw = torch.sigmoid(l1 - l0)
            gamma = torch.where(r < 0.0, gamma_raw, torch.zeros_like(gamma_raw)) if left_only else gamma_raw
            if prev_theta is not None:
                th_diff = float((res_it.theta_hat - prev_theta).abs().max().item()) if res_it.theta_hat.numel() > 0 else 0.0
                et_diff = (
                    float((res_it.eta_core - prev_eta).abs().max().item())
                    if (res_it.eta_core is not None and prev_eta is not None and res_it.eta_core.numel() > 0)
                    else 0.0
                )
                if max(th_diff, et_diff) < tol:
                    break
            prev_theta = res_it.theta_hat
            prev_eta = res_it.eta_core

    # Final differentiable Woodbury M-step at converged posterior responsibilities gamma
    lam0 = (1.0 - gamma) / d0
    lam1 = gamma / d1
    lam_eff = (lam0 + lam1).clamp(min=1e-8)
    d_eff = 1.0 / lam_eff
    e_eff = e if left_only else (e + (lam1 / lam_eff) * mu_b)
    res = woodbury_gauss_root(e_eff, W, d_eff, core_id, sigma_core, sigma_root, prior_scale)

    # Exact marginal log-mixture likelihood + Gaussian prior + Laplace log-det integral
    r = e - res.f_hat
    l0 = log_1mp - half_log2pi - 0.5 * torch.log(d0) - 0.5 * (r * r) / d0
    l1 = log_p - half_log2pi - 0.5 * torch.log(d1) - 0.5 * ((r + mu_b) ** 2) / d1
    log_p_e = torch.logaddexp(l0, l1).sum()
    gamma_raw_f = torch.sigmoid((l1 - l0).detach())
    gamma_final = torch.where(r.detach() < 0.0, gamma_raw_f, torch.zeros_like(gamma_raw_f)) if left_only else gamma_raw_f

    has_root = sigma_root is not None and float(sigma_root.detach()) > 0.0
    p_diag = _prior_prec_diag(res.theta_hat.shape[0], has_root, prior_scale, dev, dtype)
    prior_pen = 0.5 * (p_diag * res.theta_hat * res.theta_hat).sum()
    if res.eta_core is not None and sigma_core is not None and float(sigma_core.detach()) > 0.0:
        prior_pen = prior_pen + 0.5 * (res.eta_core * res.eta_core).sum() / (sigma_core * sigma_core)

    nll_sum = -log_p_e + prior_pen + 0.5 * res.logdet_H
    nll_mean = nll_sum / max(m, 1)

    return WoodburyResult(
        nll_sum=nll_sum,
        nll_mean=nll_mean,
        theta_hat=res.theta_hat,
        eta_core=res.eta_core,
        f_hat=res.f_hat,
        e_hat_loo=res.e_hat_loo,
        v_loo=res.v_loo,
        weights=(1.0 - gamma_final),
        gamma_blunder=gamma_final,
        logdet_H=res.logdet_H,
    )


def predict_unvisited_from_posterior(
    W_new: torch.Tensor,
    core_new: Optional[torch.Tensor],
    theta_hat: torch.Tensor,
    eta_core: Optional[torch.Tensor],
    sigma_root: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Predict latent shift `w_u^T theta_hat + eta_{root} + eta_{core(u)}` for unvisited kids."""
    W_aug = _augment_W_with_root(W_new, sigma_root)
    if W_aug.shape[1] > 0:
        pred = W_aug @ theta_hat
    else:
        pred = torch.zeros(W_new.shape[0], device=W_new.device, dtype=W_new.dtype)
    if eta_core is not None and core_new is not None:
        max_g = eta_core.shape[0]
        valid = (core_new >= 0) & (core_new < max_g)
        if valid.any():
            pred = pred.clone()
            pred[valid] = pred[valid] + eta_core[core_new[valid]]
    return pred


# ---------------------------------------------------------------------------
# FactorHead Architectures (`conv3x3_pool` & `pooled_mlp`)
# ---------------------------------------------------------------------------

def _make_norm2d(ch: int, norm: str) -> nn.Module:
    if norm == "bn":
        return nn.BatchNorm2d(ch)
    if norm == "gn":
        groups = min(4, ch)
        while ch % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, ch)
    raise ValueError(f"Unknown norm: {norm}")


class FactorHead(nn.Module):
    """Per-child latent-factor head mapping frozen trunk/T2 features -> (b_c, w_c, s_c, logit_p_c).

    Architectures:
      - `conv3x3_pool`: matches `Conv3x3PoolHead` in `minions_lattice_learner.py`
      - `pooled_mlp`:   lightweight GAP+GMP (or pooled-diff for `pos_pair`) MLP
    """

    def __init__(
        self,
        in_ch: int,
        dim: int = 4,
        arch: str = "conv3x3_pool",
        hidden: int = 64,
        norm: str = "bn",
        tail: str = "student_t",
        global_p: bool = False,
        feat_mode: str = "t2_y",
        pooled_input: bool = False,
        init_s: float = 0.060,
        s_min: float = 0.015,
        s_max: float = 1.5,
        init_p: float = 0.04,
        init_mu_b: float = 0.45,
        init_sb: float = 0.55,
        sb_min: float = 0.45,
        learn_blunder_params: bool = True,
        core_etf: bool = False,
        root_etf: bool = False,
        init_sigma_core: float = 0.070,
        init_sigma_root: float = 0.150,
        learn_etf_scales: bool = True,
        anchor_energy: bool = False,
        energy_lam: float = 0.032,
        learn_energy_lam: bool = False,
        scalar_b: bool = False,
        n_board: int = 7,
    ):
        super().__init__()
        self.in_ch = int(in_ch)
        self.dim = int(dim)
        self.arch = arch
        self.tail = tail
        self.global_p = bool(global_p)
        self.feat_mode = feat_mode
        self.pooled_input = bool(pooled_input)
        self.ln_s_min = math.log(max(s_min, 1e-4))
        self.ln_s_max = math.log(max(s_max, s_min * 2.0))
        self.sb_min = float(max(sb_min, 1e-3))
        self.core_etf = bool(core_etf)
        self.root_etf = bool(root_etf)
        self.anchor_energy = bool(anchor_energy)
        self.scalar_b = bool(scalar_b)

        self.per_child_p = (tail == "mixture") and (not self.global_p)
        self._s_idx = 0 if self.scalar_b else 1
        self._w_idx = 1 if self.scalar_b else 2
        out_dim = (1 if self.scalar_b else 2) + self.dim + (1 if self.per_child_p else 0)
        cells = n_board * n_board

        if arch == "conv3x3_pool":
            if pooled_input:
                raise ValueError("conv3x3_pool requires spatial [B, C, H, W] features, not pooled_input")
            self.c3 = nn.Sequential(
                nn.Conv2d(in_ch, 16, 3, padding=1, bias=False),
                _make_norm2d(16, norm),
                nn.SiLU(),
            )
            self.sp = nn.Sequential(
                nn.Conv2d(16, 4, 1, bias=False),
                _make_norm2d(4, norm),
                nn.SiLU(),
                nn.Flatten(),
            )
            feat_dim = 4 * cells + 32
            self.mlp = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Linear(feat_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, out_dim),
            )
        elif arch == "pooled_mlp":
            if pooled_input:
                feat_dim = in_ch
            elif feat_mode == "pos_pair":
                # [GAP(h_s), GAP(h_sc), GAP(h_sc - h_s), GMP(h_sc - h_s)] -> 4 * (in_ch // 2) = 2 * in_ch
                feat_dim = 2 * in_ch
            else:
                feat_dim = 2 * in_ch
            self.mlp = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Linear(feat_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, out_dim),
            )
        else:
            raise ValueError(f"Unknown arch: {arch}")

        # Careful gauge-clean initialization:
        # b_c = 0, w_c small zero-mean, ln_s_c = log(init_s), logit_p_c = logit(init_p)
        last: nn.Linear = self.mlp[-1]  # type: ignore[assignment]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if self.dim > 0:
            nn.init.normal_(last.weight[self._w_idx : self._w_idx + self.dim], mean=0.0, std=0.02 / math.sqrt(self.dim))
        last.bias.data[self._s_idx] = math.log(max(init_s, 1e-4))
        init_lp = math.log(max(init_p, 1e-4) / max(1.0 - init_p, 1e-4))
        if self.per_child_p:
            last.bias.data[self._w_idx + self.dim] = init_lp

        # Only register `global_b` when `scalar_b=True` to preserve 100% state_dict backward compatibility!
        if self.scalar_b:
            self.global_b = nn.Parameter(torch.zeros(()))
        else:
            self.global_b = None

        # Global mixture / ETF / energy anchor scalars
        self.global_logit_p = nn.Parameter(torch.tensor(init_lp), requires_grad=(tail == "mixture" and self.global_p))
        self.raw_mu_b = nn.Parameter(
            torch.tensor(_inv_softplus(max(init_mu_b, 1e-3))),
            requires_grad=(tail == "mixture" and learn_blunder_params),
        )
        self.raw_sb = nn.Parameter(
            torch.tensor(_inv_softplus(max(init_sb - self.sb_min, 1e-3))),
            requires_grad=(tail == "mixture" and learn_blunder_params),
        )
        self.raw_sigma_core = nn.Parameter(
            torch.tensor(_inv_softplus(max(init_sigma_core, 1e-4))),
            requires_grad=(self.core_etf and learn_etf_scales),
        )
        self.raw_sigma_root = nn.Parameter(
            torch.tensor(_inv_softplus(max(init_sigma_root, 1e-4))),
            requires_grad=(self.root_etf and learn_etf_scales),
        )
        self.energy_lam_param = nn.Parameter(
            torch.tensor(float(energy_lam)),
            requires_grad=(self.anchor_energy and learn_energy_lam),
        )

    @property
    def mu_b(self) -> torch.Tensor:
        return F.softplus(self.raw_mu_b) + 1e-3

    @property
    def sb(self) -> torch.Tensor:
        return self.sb_min + F.softplus(self.raw_sb)

    @property
    def sigma_core(self) -> Optional[torch.Tensor]:
        return F.softplus(self.raw_sigma_core) if self.core_etf else None

    @property
    def sigma_root(self) -> Optional[torch.Tensor]:
        return F.softplus(self.raw_sigma_root) if self.root_etf else None

    @property
    def energy_lam(self) -> torch.Tensor:
        return self.energy_lam_param

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.arch == "conv3x3_pool":
            z = self.c3(x)
            feat = torch.cat([self.sp(z), z.mean(dim=(2, 3)), z.amax(dim=(2, 3))], dim=1)
        elif self.pooled_input:
            feat = x
        elif self.feat_mode == "pos_pair":
            half = x.shape[1] // 2
            hs, hsc = x[:, :half], x[:, half:]
            diff = hsc - hs
            feat = torch.cat(
                [hs.mean(dim=(2, 3)), hsc.mean(dim=(2, 3)), diff.mean(dim=(2, 3)), diff.amax(dim=(2, 3))],
                dim=1,
            )
        else:
            feat = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)

        out = self.mlp(feat)
        if self.scalar_b and self.global_b is not None:
            b_c = self.global_b.expand(out.shape[0])
        else:
            b_c = out[:, 0]
        ln_s_c = out[:, self._s_idx].clamp(self.ln_s_min, self.ln_s_max)
        s_c = torch.exp(ln_s_c)
        w_c = out[:, self._w_idx : self._w_idx + self.dim] if self.dim > 0 else out.new_zeros((out.shape[0], 0))
        if self.per_child_p:
            logit_p_c = out[:, self._w_idx + self.dim].clamp(-6.0, -0.4)
        else:
            logit_p_c = self.global_logit_p.clamp(-6.0, -0.4).expand(out.shape[0])
        return b_c, w_c, s_c, logit_p_c


def _inv_softplus(y: float) -> float:
    if y > 20.0:
        return y
    return math.log(max(math.expm1(y), 1e-6))


# ---------------------------------------------------------------------------
# Frozen gen1469 PosNet + T2Net Loader & Exact Child-Board Reconstruction
# ---------------------------------------------------------------------------

def load_frozen_backbone(model_dir: str, dev: torch.device) -> Tuple[nn.Module, nn.Module, dict]:
    """Load frozen `PosNet` (wrapped in `Trunk`) and `T2Net` from a checkpoint directory."""
    meta_path = os.path.join(model_dir, "meta.json")
    net_path = os.path.join(model_dir, "net.pt")
    t2_path = os.path.join(model_dir, "t2.pt")
    if not os.path.exists(net_path) or not os.path.exists(t2_path):
        raise FileNotFoundError(f"Expected net.pt and t2.pt in {model_dir}")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    SL.GPOOL = bool(meta.get("gpool")) or L.has_gpool(net_path) or L.has_gpool(t2_path)
    SL.GPOOL_SE = bool(meta.get("gpool_se")) or L.has_gpool_se(net_path) or L.has_gpool_se(t2_path)
    SL.NORM = meta.get("norm") or L.norm_of(net_path)

    hex_planes = bool(meta.get("hex_planes")) or L.has_hex_planes(net_path)
    t1_rich_head = bool(meta.get("t1_rich_head")) or L.has_t1_rich_head(net_path)
    pos_tf = int(meta.get("pos_tf", 0)) or L.pos_tf_of(net_path)
    vhead_res = bool(meta.get("vhead_res")) or L.has_vhead_res(t2_path)
    kid_move_gather = bool(meta.get("kid_move_gather")) or L.has_kid_move_gather(t2_path)
    kid_adv = bool(meta.get("kid_adv")) or L.has_kid_adv(t2_path)
    lview = bool(meta.get("lview", True))
    energy_arch = meta.get("energy_arch") or L.energy_arch_of(t2_path)
    t1_arch = meta.get("t1_arch", "pos:96x8")
    t2_arch = meta.get("arch", "96x6")
    n_scalars = int(meta.get("n_scalars") or L.n_scalars_of(net_path, default=L.N_SCALARS_S16))
    lv_slots = L.lv_slots_of(t2_path, default=L.LV_SLOTS_V46) if lview else L.LV_SLOTS_V46

    net1 = L.build_t1(t1_arch, hex_planes=hex_planes, rich_head=t1_rich_head, pos_tf=pos_tf, n_scalars=n_scalars).to(dev)
    sd1 = torch.load(net_path, map_location=dev)
    if isinstance(net1, L.PosNet):
        sd1 = L.pos_from_res(sd1, n_scalars=n_scalars)
    L.load_lenient(net1, sd1, "factor_lab.tier1", allow_fresh_head=t1_rich_head)
    trunk = L.Trunk(net1, update_unused_head_bn=False).to(dev)
    c_trunk = net1.stem[0].out_channels

    ch, blocks, heads = L.parse_arch(t2_arch)
    t2 = L.T2Net(
        c_trunk,
        ch,
        blocks,
        lview,
        heads,
        energy_arch=energy_arch,
        vhead_res=vhead_res,
        kid_move_gather=kid_move_gather,
        kid_adv=kid_adv,
        n_scalars=n_scalars,
        lv_slots=lv_slots,
    ).to(dev)
    sd2 = L.translate_t2(torch.load(t2_path, map_location=dev), lview, c_trunk=c_trunk, n_scalars=n_scalars, lv_slots=lv_slots)
    L.load_lenient(t2, sd2, "factor_lab.tier2", allow_fresh_ehead=False)

    trunk.eval()
    t2.eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    for p in t2.parameters():
        p.requires_grad_(False)
    return trunk, t2, meta


def reconstruct_child_pos_dense(planes: torch.Tensor, scal: torch.Tensor, lview_v2: bool = True) -> torch.Tensor:
    """Reconstruct exact post-turn opponent-perspective `PosNet` dense input `x [B, DENSE_DIM]`
    from a `t1e` child's `lview` declaration `(planes [B, 25, N, N], scal [B, 16])`.

    In `lview.rs`:
      - planes 0..6:   original friendly units
      - planes 6..12:  original enemy units
      - plane 12:      graveyards (180-deg rotation-symmetric)
      - plane 13:      enemy fate `TARGET_STAY`
      - planes 17..23: final friendly units (after moves & spawns)
      - BASE_INCOME = 3 added to current mover's money + graveyards held at end of turn.
    """
    b, _, n, _ = planes.shape
    dev = planes.device
    dtype = planes.dtype

    # Surviving enemies become next mover's units (0..6), rotated 180 deg.
    stay_mask = planes[:, 13:14]
    surv_opp = planes[:, 6:12] * stay_mask
    final_my = planes[:, 17:23]
    gy = planes[:, 12:13]

    next_my = torch.flip(surv_opp, dims=(-2, -1))
    next_opp = torch.flip(final_my, dims=(-2, -1))
    next_gy = torch.flip(gy, dims=(-2, -1))

    # End-of-turn income for current mover: BASE_INCOME (3) + graveyards occupied by final_my
    my_gy_held = (final_my.sum(dim=1, keepdim=True) * gy).sum(dim=(1, 2, 3))  # [B]
    inc = my_gy_held + 3.0

    assert planes.shape[1] == SL.SPARSE_PLANES, (planes.shape, SL.SPARSE_PLANES)
    # Build sparse planes [B, SPARSE_PLANES, N, N] (PosNet reads 0..13 + LV_WATER=25)
    out_planes = torch.zeros((b, SL.SPARSE_PLANES, n, n), device=dev, dtype=dtype)
    out_planes[:, 0:6] = next_my
    out_planes[:, 6:12] = next_opp
    out_planes[:, 12:13] = next_gy
    out_planes[:, L.LV_WATER : L.LV_WATER + 1] = torch.flip(planes[:, L.LV_WATER : L.LV_WATER + 1], dims=(-2, -1))

    # Swap mover <-> opponent scalars
    sc = scal.clone()
    out_sc = torch.zeros_like(sc)
    out_sc[:, 0] = sc[:, 1]
    out_sc[:, 1] = sc[:, 0] + inc / 10.0
    # Reinforcements: side 0 in [2..7], side 1 in [7..12]
    out_sc[:, 2:7] = sc[:, 7:12]
    out_sc[:, 7:12] = sc[:, 2:7]
    if lview_v2:
        # V2 overwrites sc[3]=nw_diff, sc[6]=my_esc, sc[8]=opp_esc, sc[11]=gy_diff
        out_sc[:, 3] = -(sc[:, 3] + inc / 20.0)
        out_sc[:, 6] = sc[:, 8]
        out_sc[:, 8] = sc[:, 6]
        out_sc[:, 11] = -sc[:, 11]
    out_sc[:, 12] = (sc[:, 12] - (1.0 / 30.0)).clamp(min=0.0)

    return torch.cat([out_planes.reshape(b, SL.SPARSE_DIM), out_sc], dim=1)


# ---------------------------------------------------------------------------
# Fast Streaming MLTE Data Loader & Feature Cache (`FactorDataset`)
# ---------------------------------------------------------------------------

@dataclass
class RawRootsBundle:
    """Raw sparse MLTE root groups (host memory) prior to backbone feature extraction."""
    root_act: np.ndarray        # [G, MAX_ACTIVE] u2
    root_cnt: np.ndarray        # [G] u1
    root_scal: np.ndarray       # [G, N_SCALARS] f4
    root_q: np.ndarray          # [G] f4
    child_act: np.ndarray       # [M, MAX_ACTIVE] u2
    child_cnt: np.ndarray       # [M] u1
    child_scal: np.ndarray      # [M, N_SCALARS] f4
    visits: np.ndarray          # [M] f4
    q: np.ndarray               # [M] f4
    v0: np.ndarray              # [M] f4
    prior: np.ndarray           # [M] f4
    core_id: np.ndarray         # [M] i32
    f_id: np.ndarray            # [M] i32
    root_off: np.ndarray        # [G + 1] i64
    core_mode: str
    root_source: List[str]      # [G] e.g. "gen1469/chunk_11_00000.bin#240"


def _read_mlte_chunk(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        head = f.read(16)
        assert head[:4] == b"MLTE", (path, head[:4])
        count, rec = np.frombuffer(head[8:16], "<u4")
        count, rec = int(count), int(rec)
        if count == 0:
            return np.zeros(0, L.E_DTYPE)
        if rec == L.E_DTYPE.itemsize:
            arr = np.empty(count, L.E_DTYPE)
            got = f.readinto(arr.view(np.uint8))
            assert got == count * rec, (path, got, count * rec)
            return arr
        assert rec == L.E_DTYPE_V1.itemsize, (path, rec)
        tmp = np.empty(count, L.E_DTYPE_V1)
        got = f.readinto(tmp.view(np.uint8))
        assert got == count * rec, (path, got, count * rec)
        arr = np.empty(count, L.E_DTYPE)
        for k in L.E_DTYPE_V1.names:
            arr[k] = tmp[k]
        arr["q"] = arr["sv"] = arr["prior"] = np.nan
        return arr


def load_raw_roots(
    dirs: Sequence[str],
    max_roots: Optional[int] = None,
    max_roots_per_gen: Optional[int] = None,
    min_total_visits: float = 200.0,
    min_ver_kids: int = 4,
    ver_threshold: float = 2.0,
    min_kid_visits: float = 1.0,
    max_kids_per_root: Optional[int] = None,
    core_mode: str = "fc",
    seed: int = 0,
) -> RawRootsBundle:
    """Stream `MLTE` chunks from `dirs` and extract filtered root groups with Core (`FC`/`F`/`FM`) IDs."""
    rng = np.random.default_rng(seed)
    r_act_l, r_cnt_l, r_scal_l, r_q_l, r_src_l = [], [], [], [], []
    c_act_l, c_cnt_l, c_scal_l = [], [], []
    vis_l, q_l, v0_l, pri_l, cid_l, fid_l = [], [], [], [], [], []
    offs = [0]
    total_roots = 0

    for d in dirs:
        chunks = sorted(glob.glob(os.path.join(d, "t1e", "chunk_*.bin")))
        if not chunks and os.path.isfile(d):
            chunks = [d]
        gen_tag = os.path.basename(os.path.normpath(d))
        gen_roots = 0
        for p in chunks:
            if max_roots is not None and total_roots >= max_roots:
                break
            if max_roots_per_gen is not None and gen_roots >= max_roots_per_gen:
                break
            recs = _read_mlte_chunk(p)
            if len(recs) == 0:
                continue
            starts = np.flatnonzero(recs["kind"] == 0)
            if len(starts) == 0:
                continue
            ends = np.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = len(recs)
            chunk_tag = os.path.basename(p)

            for grp_in_chunk, (s_idx, e_idx) in enumerate(zip(starts.tolist(), ends.tolist())):
                if max_roots is not None and total_roots >= max_roots:
                    break
                if max_roots_per_gen is not None and gen_roots >= max_roots_per_gen:
                    break
                kids = recs[s_idx + 1 : e_idx]
                if len(kids) < min_ver_kids:
                    continue
                valid = (kids["kind"] == 1) & (~np.isnan(kids["q"])) & (~np.isnan(kids["sv"]))
                if not valid.any():
                    continue
                kids = kids[valid]
                vis = kids["visits"]
                if float(vis.sum()) < min_total_visits:
                    continue
                if int((vis >= ver_threshold).sum()) < min_ver_kids:
                    continue

                if min_kid_visits > 1.0:
                    keep = vis >= min_kid_visits
                    if int(keep.sum()) < min_ver_kids:
                        continue
                    kids = kids[keep]
                    vis = kids["visits"]

                if max_kids_per_root is not None and len(kids) > max_kids_per_root:
                    # Keep highest-visit kids plus a random sample of lower-visit kids for breadth
                    order = np.argsort(-vis)
                    top_k = max_kids_per_root // 2
                    rem = order[top_k:]
                    pick_rem = rng.choice(rem, size=max_kids_per_root - top_k, replace=False)
                    sel = np.sort(np.concatenate([order[:top_k], pick_rem]))
                    kids = kids[sel]

                cids, fids = extract_core_keys_for_group(
                    kids["active"], kids["n_active"], mode=core_mode, n_board=SL.N
                )

                root_rec = recs[s_idx]
                r_act_l.append(root_rec["active"].copy())
                r_cnt_l.append(root_rec["n_active"])
                r_scal_l.append(root_rec["scalars"].copy())
                r_q_l.append(float(root_rec["q"]))
                r_src_l.append(f"{gen_tag}/{chunk_tag}#{grp_in_chunk}")

                c_act_l.append(kids["active"].copy())
                c_cnt_l.append(kids["n_active"].copy())
                c_scal_l.append(kids["scalars"].copy())
                vis_l.append(kids["visits"].copy())
                q_l.append(kids["q"].copy())
                v0_l.append(kids["sv"].copy())
                pri_l.append(kids["prior"].copy())
                cid_l.append(cids)
                fid_l.append(fids)
                offs.append(offs[-1] + len(kids))

                total_roots += 1
                gen_roots += 1

    if total_roots == 0:
        raise RuntimeError(f"No valid MLTE roots found in {dirs}")

    return RawRootsBundle(
        root_act=np.stack(r_act_l, axis=0),
        root_cnt=np.asarray(r_cnt_l, dtype=np.uint8),
        root_scal=np.stack(r_scal_l, axis=0).astype(np.float32),
        root_q=np.asarray(r_q_l, dtype=np.float32),
        child_act=np.concatenate(c_act_l, axis=0),
        child_cnt=np.concatenate(c_cnt_l, axis=0),
        child_scal=np.concatenate(c_scal_l, axis=0).astype(np.float32),
        visits=np.concatenate(vis_l, axis=0).astype(np.float32),
        q=np.concatenate(q_l, axis=0).astype(np.float32),
        v0=np.concatenate(v0_l, axis=0).astype(np.float32),
        prior=np.concatenate(pri_l, axis=0).astype(np.float32),
        core_id=np.concatenate(cid_l, axis=0).astype(np.int32),
        f_id=np.concatenate(fid_l, axis=0).astype(np.int32),
        root_off=np.asarray(offs, dtype=np.int64),
        core_mode=core_mode,
        root_source=r_src_l,
    )


class FactorDataset:
    """In-memory dataset of extracted frozen backbone features + per-child metadata per root."""

    def __init__(
        self,
        feats: torch.Tensor,          # [M, C, 7, 7] or [M, F] fp16/fp32
        e_base: np.ndarray,           # [M] f32
        z_e: np.ndarray,              # [M] f32 within-Core z_C(E)
        v0: np.ndarray,               # [M] f32
        q: np.ndarray,                # [M] f32
        visits: np.ndarray,           # [M] f32
        core_id: np.ndarray,          # [M] i32
        f_id: np.ndarray,             # [M] i32
        root_off: np.ndarray,         # [G + 1] i64
        root_q: np.ndarray,           # [G] f32
        feat_mode: str,
        pooled: bool,
        core_mode: str = "fc",
        root_source: Optional[List[str]] = None,
        raw_root_act: Optional[np.ndarray] = None,
        raw_root_cnt: Optional[np.ndarray] = None,
        raw_root_scal: Optional[np.ndarray] = None,
        raw_child_act: Optional[np.ndarray] = None,
        raw_child_cnt: Optional[np.ndarray] = None,
        raw_child_scal: Optional[np.ndarray] = None,
    ):
        self.feats = feats
        self.e_base = e_base.astype(np.float32)
        self.z_e = z_e.astype(np.float32)
        self.v0 = v0.astype(np.float32)
        self.q = q.astype(np.float32)
        self.visits = visits.astype(np.float32)
        self.core_id = core_id.astype(np.int32)
        self.f_id = f_id.astype(np.int32)
        self.root_off = root_off.astype(np.int64)
        self.root_q = root_q.astype(np.float32)
        self.feat_mode = feat_mode
        self.pooled = bool(pooled)
        self.core_mode = core_mode
        self.root_source = root_source if root_source is not None else [f"root#{i}" for i in range(len(self.root_off) - 1)]
        self.raw_root_act = raw_root_act
        self.raw_root_cnt = raw_root_cnt
        self.raw_root_scal = raw_root_scal
        self.raw_child_act = raw_child_act
        self.raw_child_cnt = raw_child_cnt
        self.raw_child_scal = raw_child_scal

        self.num_roots = len(self.root_off) - 1
        self.num_kids = len(self.v0)
        self.in_ch = int(self.feats.shape[1])

    def save(self, path: str, include_raw: bool = False) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "feats": self.feats,
            "e_base": self.e_base,
            "z_e": self.z_e,
            "v0": self.v0,
            "q": self.q,
            "visits": self.visits,
            "core_id": self.core_id,
            "f_id": self.f_id,
            "root_off": self.root_off,
            "root_q": self.root_q,
            "feat_mode": self.feat_mode,
            "pooled": self.pooled,
            "core_mode": self.core_mode,
            "root_source": self.root_source,
        }
        if include_raw and self.raw_root_act is not None:
            payload.update(
                {
                    "raw_root_act": self.raw_root_act,
                    "raw_root_cnt": self.raw_root_cnt,
                    "raw_root_scal": self.raw_root_scal,
                    "raw_child_act": self.raw_child_act,
                    "raw_child_cnt": self.raw_child_cnt,
                    "raw_child_scal": self.raw_child_scal,
                }
            )
        torch.save(payload, path)

    @staticmethod
    def load(path: str) -> "FactorDataset":
        d = torch.load(path, map_location="cpu", weights_only=False)
        return FactorDataset(
            feats=d["feats"],
            e_base=d["e_base"],
            z_e=d["z_e"],
            v0=d["v0"],
            q=d["q"],
            visits=d["visits"],
            core_id=d["core_id"],
            f_id=d["f_id"],
            root_off=d["root_off"],
            root_q=d["root_q"],
            feat_mode=d["feat_mode"],
            pooled=bool(d["pooled"]),
            core_mode=d.get("core_mode", "fc"),
            root_source=d.get("root_source"),
            raw_root_act=d.get("raw_root_act"),
            raw_root_cnt=d.get("raw_root_cnt"),
            raw_root_scal=d.get("raw_root_scal"),
            raw_child_act=d.get("raw_child_act"),
            raw_child_cnt=d.get("raw_child_cnt"),
            raw_child_scal=d.get("raw_child_scal"),
        )


@torch.no_grad()
def extract_features_dataset(
    raw: RawRootsBundle,
    trunk: nn.Module,
    t2: nn.Module,
    dev: torch.device,
    feat_mode: str = "t2_y",
    pool_only: bool = False,
    batch_kids: int = 2048,
    lview_v2: bool = True,
    keep_raw: bool = False,
    save_min_visits: float = 1.0,
    save_max_kids: Optional[int] = None,
    seed: int = 0,
) -> FactorDataset:
    """Run frozen `PosNet` trunk + `T2Net` body to extract per-child features and `e_base`.

    Always computes `e_base` and within-Core `z_C(E)` on ALL children in `raw` BEFORE
    any optional `save_min_visits` / `save_max_kids` cache compaction (#461 P1), guaranteeing
    exact train/val `z_C(E)` parity!
    """
    g_tot = len(raw.root_q)
    m_tot = len(raw.v0)

    r_act = torch.from_numpy(np.ascontiguousarray(raw.root_act).view(np.int16))
    r_cnt = torch.from_numpy(np.ascontiguousarray(raw.root_cnt))
    L._mask_inactive_(r_act, r_cnt)
    r_scal = torch.from_numpy(np.ascontiguousarray(raw.root_scal, dtype=np.float32))

    c_act = torch.from_numpy(np.ascontiguousarray(raw.child_act).view(np.int16))
    c_cnt = torch.from_numpy(np.ascontiguousarray(raw.child_cnt))
    L._mask_inactive_(c_act, c_cnt)
    c_scal = torch.from_numpy(np.ascontiguousarray(raw.child_scal, dtype=np.float32))

    # 1. Compute frozen root trunk images h_root [G, C_trunk, N, N]
    h_chunks = []
    for a in range(0, g_tot, 256):
        b = min(g_tot, a + 256)
        rx = L.dense_masked(r_act[a:b].to(dev), r_scal[a:b].to(dev))
        h = trunk.forward_trunk(rx) if hasattr(trunk, "forward_trunk") else trunk(rx)[0]
        h_chunks.append(h.half().cpu())
    h_roots_cpu = torch.cat(h_chunks, dim=0)
    c_trunk = int(h_roots_cpu.shape[1])
    c_t2 = int(t2.inp[0].out_channels)
    n_board = int(h_roots_cpu.shape[2])

    # Precompute root index per child
    counts = np.diff(raw.root_off)
    child_gid = np.repeat(np.arange(g_tot, dtype=np.int64), counts)

    # Determine which children are kept in the output cache (AFTER z_C(E) is computed on all kids!)
    do_compact = (save_min_visits > 1.0) or (save_max_kids is not None)
    if do_compact:
        rng = np.random.default_rng(seed)
        keep_mask = np.zeros(m_tot, dtype=bool)
        new_offs = [0]
        for g in range(g_tot):
            lo, hi = int(raw.root_off[g]), int(raw.root_off[g + 1])
            vis_g = raw.visits[lo:hi]
            idx_g = np.flatnonzero(vis_g >= save_min_visits)
            if save_max_kids is not None and len(idx_g) > save_max_kids:
                order = idx_g[np.argsort(-vis_g[idx_g])]
                top_k = save_max_kids // 2
                rem = order[top_k:]
                pick_rem = rng.choice(rem, size=save_max_kids - top_k, replace=False)
                idx_g = np.sort(np.concatenate([order[:top_k], pick_rem]))
            keep_mask[lo + idx_g] = True
            new_offs.append(new_offs[-1] + len(idx_g))
        keep_idx = np.flatnonzero(keep_mask)
        m_save = len(keep_idx)
        out_off = np.asarray(new_offs, dtype=np.int64)
        # Map global index -> compact output index (-1 if dropped)
        compact_pos = np.full(m_tot, -1, dtype=np.int64)
        compact_pos[keep_idx] = np.arange(m_save, dtype=np.int64)
    else:
        keep_idx = None
        m_save = m_tot
        out_off = raw.root_off
        compact_pos = None

    if feat_mode == "t2_y":
        out_shape = (m_save, 2 * c_t2) if pool_only else (m_save, c_t2, n_board, n_board)
    elif feat_mode == "pos_pair":
        out_shape = (m_save, 4 * c_trunk) if pool_only else (m_save, 2 * c_trunk, n_board, n_board)
    else:
        raise ValueError(f"Unknown feat_mode: {feat_mode}")

    feats_out = torch.empty(out_shape, dtype=torch.float16)
    e_base_all = np.empty(m_tot, dtype=np.float32)

    w_inp = t2.inp[0].weight
    c_in_h = c_trunk
    assert w_inp.shape[1] == c_in_h + SL.SPARSE_PLANES + SL.N_SCALARS, (w_inp.shape, c_in_h, SL.SPARSE_PLANES)

    for a in range(0, m_tot, batch_kids):
        b = min(m_tot, a + batch_kids)
        gids = child_gid[a:b]
        uniq_g, inv = np.unique(gids, return_inverse=True)
        h_sub = h_roots_cpu[uniq_g].to(dev, dtype=torch.float32)
        grp_dev = torch.from_numpy(inv.astype(np.int64)).to(dev)

        planes = L.sparse_planes_masked(c_act[a:b].to(dev))
        scal = c_scal[a:b].to(dev)

        # Exact T2Net forward_energy body -> y [B, c_t2, N, N] and e_base [B] on ALL children
        yh = F.conv2d(h_sub, w_inp[:, :c_in_h])
        yp = F.conv2d(planes, w_inp[:, c_in_h : c_in_h + SL.SPARSE_PLANES])
        ys = F.linear(scal, w_inp[:, c_in_h + SL.SPARSE_PLANES :, 0, 0])[:, :, None, None]
        y = t2.blocks(t2.inp[2](t2.inp[1](yh[grp_dev] + yp + ys)))
        e_b = t2.ehead(y.float()).squeeze(1)
        e_base_all[a:b] = e_b.cpu().numpy()

        # Only compute/store spatial/pos_pair features for kept children (fast & low RAM!)
        if compact_pos is not None:
            loc_dst = compact_pos[a:b]
            loc_keep = np.flatnonzero(loc_dst >= 0)
            if len(loc_keep) == 0:
                continue
            dst_idx = loc_dst[loc_keep]
            keep_t = torch.from_numpy(loc_keep.astype(np.int64)).to(dev)
            y_k = y[keep_t]
            planes_k = planes[keep_t]
            scal_k = scal[keep_t]
            grp_k = grp_dev[keep_t]
        else:
            dst_idx = None
            y_k, planes_k, scal_k, grp_k = y, planes, scal, grp_dev

        if feat_mode == "t2_y":
            if pool_only:
                f_b = torch.cat([y_k.mean(dim=(2, 3)), y_k.amax(dim=(2, 3))], dim=1)
            else:
                f_b = y_k
        else:
            # pos_pair: (trunk(s), rot180(trunk(s_c)))
            cx = reconstruct_child_pos_dense(planes_k, scal_k, lview_v2=lview_v2)
            hc = trunk.forward_trunk(cx) if hasattr(trunk, "forward_trunk") else trunk(cx)[0]
            hc_rot = torch.flip(hc, dims=(-2, -1))
            hs_exp = h_sub[grp_k]
            if pool_only:
                diff = hc_rot - hs_exp
                f_b = torch.cat(
                    [
                        hs_exp.mean(dim=(2, 3)),
                        hc_rot.mean(dim=(2, 3)),
                        diff.mean(dim=(2, 3)),
                        diff.amax(dim=(2, 3)),
                    ],
                    dim=1,
                )
            else:
                f_b = torch.cat([hs_exp, hc_rot], dim=1)

        if dst_idx is not None:
            feats_out[dst_idx] = f_b.half().cpu()
        else:
            feats_out[a:b] = f_b.half().cpu()

    # Compute per-root within-Core z_C(E) over ALL valid n>=1 children BEFORE compaction!
    z_e_all = np.empty(m_tot, dtype=np.float32)
    for g in range(g_tot):
        lo, hi = int(raw.root_off[g]), int(raw.root_off[g + 1])
        z_e_all[lo:hi] = compute_core_energy_z(e_base_all[lo:hi], raw.core_id[lo:hi])

    if keep_idx is not None:
        e_base_out = e_base_all[keep_idx]
        z_e_out = z_e_all[keep_idx]
        v0_out = raw.v0[keep_idx]
        q_out = raw.q[keep_idx]
        vis_out = raw.visits[keep_idx]
        cid_out = raw.core_id[keep_idx]
        fid_out = raw.f_id[keep_idx]
        c_act_out = raw.child_act[keep_idx] if keep_raw else None
        c_cnt_out = raw.child_cnt[keep_idx] if keep_raw else None
        c_scal_out = raw.child_scal[keep_idx] if keep_raw else None
    else:
        e_base_out, z_e_out = e_base_all, z_e_all
        v0_out, q_out, vis_out = raw.v0, raw.q, raw.visits
        cid_out, fid_out = raw.core_id, raw.f_id
        c_act_out = raw.child_act if keep_raw else None
        c_cnt_out = raw.child_cnt if keep_raw else None
        c_scal_out = raw.child_scal if keep_raw else None

    return FactorDataset(
        feats=feats_out,
        e_base=e_base_out,
        z_e=z_e_out,
        v0=v0_out,
        q=q_out,
        visits=vis_out,
        core_id=cid_out,
        f_id=fid_out,
        root_off=out_off,
        root_q=raw.root_q,
        feat_mode=feat_mode,
        pooled=pool_only,
        core_mode=raw.core_mode,
        root_source=raw.root_source,
        raw_root_act=raw.root_act if keep_raw else None,
        raw_root_cnt=raw.root_cnt if keep_raw else None,
        raw_root_scal=raw.root_scal if keep_raw else None,
        raw_child_act=c_act_out,
        raw_child_cnt=c_cnt_out,
        raw_child_scal=c_scal_out,
    )


# ---------------------------------------------------------------------------
# Training Loop (Strictly Leakage-Free Woodbury Marginal NLL + LOO Aux Loss)
# ---------------------------------------------------------------------------

def _solve_root_objective(
    model: FactorHead,
    e: torch.Tensor,
    w_c: torch.Tensor,
    s_c: torch.Tensor,
    logit_p_c: torch.Tensor,
    tau2: torch.Tensor,
    core_id: torch.Tensor,
    tail: str,
    nu: float,
    em_steps: int,
    prior_scale: float,
    mix_left_only: bool = False,
) -> WoodburyResult:
    s2 = s_c * s_c
    d0 = s2 + tau2
    cid = core_id if model.core_etf else None
    sc = model.sigma_core if model.core_etf else None
    sr = model.sigma_root if model.root_etf else None

    if tail == "gauss":
        return woodbury_gauss_root(e, w_c, d0, cid, sc, sr, prior_scale=prior_scale)
    if tail == "student_t":
        return woodbury_student_t_root(e, w_c, d0, nu=nu, core_id=cid, sigma_core=sc, sigma_root=sr, prior_scale=prior_scale, em_steps=em_steps)
    if tail == "mixture":
        return woodbury_mixture_root(
            e, w_c, s2, tau2, logit_p_c, model.mu_b, model.sb,
            core_id=cid, sigma_core=sc, sigma_root=sr, prior_scale=prior_scale,
            em_steps=em_steps, left_only=mix_left_only,
        )
    raise ValueError(f"Unknown tail: {tail}")


def train_factor_model(
    model: FactorHead,
    train_ds: FactorDataset,
    transform: ValueTransform,
    dn_cfg: DriftNoiseConfig,
    dev: torch.device,
    epochs: int = 10,
    batch_roots: int = 16,
    lr: float = 2e-3,
    wd: float = 1e-4,
    w_reg: float = 0.0,
    b_reg: float = 0.0,
    loo_weight: float = 0.0,
    nu: float = 3.5,
    em_steps: int = 8,
    prior_scale: float = 1.0,
    mix_left_only: bool = False,
    min_train_visits: float = 4.0,
    max_train_kids: int = 128,
    min_kids_per_root: int = 4,
    val_ds: Optional[FactorDataset] = None,
    seed: int = 0,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Train `FactorHead` end-to-end via exact Woodbury Marginal NLL + zero-extra-solve LOO loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(dev)

    # Pre-index eligible children per root (n >= min_train_visits)
    eligible_roots: List[int] = []
    root_rows: List[np.ndarray] = []
    for g in range(train_ds.num_roots):
        lo, hi = int(train_ds.root_off[g]), int(train_ds.root_off[g + 1])
        vis = train_ds.visits[lo:hi]
        idx = lo + np.flatnonzero(vis >= min_train_visits)
        if len(idx) >= min_kids_per_root:
            eligible_roots.append(g)
            root_rows.append(idx)

    if not eligible_roots:
        raise RuntimeError(f"No training roots with >= {min_kids_per_root} kids having visits >= {min_train_visits}")

    # Pre-transform static arrays on CPU
    g_v0_all = transform.fwd_np(train_ds.v0)
    g_q_all = transform.fwd_np(train_ds.q)
    beta_all = dn_cfg.beta_torch(torch.from_numpy(train_ds.visits)).numpy()
    tau2_all = dn_cfg.tau2_torch(torch.from_numpy(train_ds.visits)).numpy()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total_steps = max(1, epochs * math.ceil(len(eligible_roots) / batch_roots))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    history: Dict[str, List[float]] = {"train_nll": [], "train_loo": [], "val_nll": []}
    t_start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(eligible_roots))
        ep_nll = 0.0
        ep_loo = 0.0
        ep_roots = 0

        for bi in range(0, len(perm), batch_roots):
            batch_ids = perm[bi : bi + batch_roots]
            sel_parts = []
            slices = []
            cur = 0
            for idx_pos in batch_ids:
                rows = root_rows[int(idx_pos)]
                if len(rows) > max_train_kids:
                    rows = rng.choice(rows, size=max_train_kids, replace=False)
                sel_parts.append(rows)
                slices.append((cur, cur + len(rows)))
                cur += len(rows)

            all_rows = np.concatenate(sel_parts)
            x_b = train_ds.feats[all_rows].to(dev, dtype=torch.float32)
            gv0_b = torch.from_numpy(g_v0_all[all_rows]).to(dev)
            gq_b = torch.from_numpy(g_q_all[all_rows]).to(dev)
            beta_b = torch.from_numpy(beta_all[all_rows]).to(dev)
            tau2_b = torch.from_numpy(tau2_all[all_rows]).to(dev)
            ze_b = torch.from_numpy(train_ds.z_e[all_rows]).to(dev)
            cid_b = torch.from_numpy(train_ds.core_id[all_rows].astype(np.int64)).to(dev)

            opt.zero_grad(set_to_none=True)
            b_c, w_c, s_c, lp_c = model(x_b)

            mu0 = gv0_b + b_c
            if model.anchor_energy:
                mu0 = mu0 + model.energy_lam * ze_b
            e_all = (gq_b - beta_b) - mu0

            loss_nll = x_b.new_zeros(())
            loss_loo = x_b.new_zeros(())
            n_g = 0

            for a, b in slices:
                if b - a < min_kids_per_root:
                    continue
                # Remap core_ids to compact 0..G_sub-1 for this subsampled root
                _, cid_sub = torch.unique(cid_b[a:b], return_inverse=True)
                res = _solve_root_objective(
                    model,
                    e_all[a:b],
                    w_c[a:b],
                    s_c[a:b],
                    lp_c[a:b],
                    tau2_b[a:b],
                    cid_sub,
                    tail=model.tail,
                    nu=nu,
                    em_steps=em_steps,
                    prior_scale=prior_scale,
                    mix_left_only=mix_left_only,
                )
                loss_nll = loss_nll + res.nll_mean
                if loo_weight > 0.0:
                    # Strictly leakage-free LOO predictive loss (blunder-weighted Huber/MSE)
                    err_loo = e_all[a:b] - res.e_hat_loo
                    wt = res.weights.detach().clamp(min=0.05)
                    # Normalized by predictive scale so LOO loss is comparable to NLL across transforms
                    scale = (s_c[a:b].detach() ** 2 + tau2_b[a:b]).clamp(min=1e-6)
                    loo_term = (wt * (err_loo * err_loo) / scale).sum() / wt.sum().clamp(min=1e-6)
                    loss_loo = loss_loo + loo_term
                n_g += 1

            if n_g == 0:
                continue
            loss_nll = loss_nll / n_g
            loss_loo = loss_loo / n_g
            reg_term = w_reg * (w_c * w_c).mean() if (w_reg > 0.0 and model.dim > 0) else x_b.new_zeros(())
            if b_reg > 0.0 and not model.scalar_b:
                b_centered = b_c - b_c.mean()
                reg_term = reg_term + b_reg * (b_centered * b_centered).mean()
            loss = loss_nll + loo_weight * loss_loo + reg_term
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

            ep_nll += float(loss_nll.detach()) * n_g
            ep_loo += float(loss_loo.detach()) * n_g
            ep_roots += n_g

        mean_nll = ep_nll / max(ep_roots, 1)
        mean_loo = ep_loo / max(ep_roots, 1)
        history["train_nll"].append(mean_nll)
        history["train_loo"].append(mean_loo)

        val_nll = float("nan")
        if val_ds is not None:
            val_nll = compute_dataset_nll(
                model, val_ds, transform, dn_cfg, dev,
                nu=nu, em_steps=em_steps, prior_scale=prior_scale,
                mix_left_only=mix_left_only,
                min_visits=min_train_visits, max_kids=max_train_kids,
            )
            history["val_nll"].append(val_nll)

        if verbose:
            extras = []
            if model.root_etf and model.sigma_root is not None:
                extras.append(f"s_root={float(model.sigma_root.detach()):.3f}")
            if model.core_etf and model.sigma_core is not None:
                extras.append(f"s_core={float(model.sigma_core.detach()):.3f}")
            if model.tail == "mixture":
                extras.append(f"mu_b={float(model.mu_b.detach()):.3f} sb={float(model.sb.detach()):.3f}")
            if model.scalar_b and model.global_b is not None:
                extras.append(f"b0={float(model.global_b.detach()):+.3f}")
            val_str = f" val_nll={val_nll:.4f}" if math.isfinite(val_nll) else ""
            print(
                f"[ep {ep:02d}/{epochs}] train_nll={mean_nll:.4f} loo={mean_loo:.4f}{val_str} "
                f"{' '.join(extras)} ({time.time() - t_start:.1f}s)",
                flush=True,
            )

    model.eval()
    return history


@torch.no_grad()
def compute_dataset_nll(
    model: FactorHead,
    ds: FactorDataset,
    transform: ValueTransform,
    dn_cfg: DriftNoiseConfig,
    dev: torch.device,
    nu: float = 3.5,
    em_steps: int = 8,
    prior_scale: float = 1.0,
    mix_left_only: bool = False,
    min_visits: float = 4.0,
    max_kids: int = 256,
) -> float:
    model.eval()
    g_v0 = transform.fwd_np(ds.v0)
    g_q = transform.fwd_np(ds.q)
    beta = dn_cfg.beta_torch(torch.from_numpy(ds.visits)).numpy()
    tau2 = dn_cfg.tau2_torch(torch.from_numpy(ds.visits)).numpy()
    tot_nll = 0.0
    n_g = 0
    for g in range(ds.num_roots):
        lo, hi = int(ds.root_off[g]), int(ds.root_off[g + 1])
        idx = lo + np.flatnonzero(ds.visits[lo:hi] >= min_visits)
        if len(idx) < 4:
            continue
        if len(idx) > max_kids:
            order = np.argsort(-ds.visits[idx])[:max_kids]
            idx = idx[order]
        x = ds.feats[idx].to(dev, dtype=torch.float32)
        b_c, w_c, s_c, lp_c = model(x)
        gv0 = torch.from_numpy(g_v0[idx]).to(dev)
        gq = torch.from_numpy(g_q[idx]).to(dev)
        bt = torch.from_numpy(beta[idx]).to(dev)
        t2 = torch.from_numpy(tau2[idx]).to(dev)
        ze = torch.from_numpy(ds.z_e[idx]).to(dev)
        _, cid = torch.unique(torch.from_numpy(ds.core_id[idx].astype(np.int64)).to(dev), return_inverse=True)
        mu0 = gv0 + b_c + (model.energy_lam * ze if model.anchor_energy else 0.0)
        e = (gq - bt) - mu0
        res = _solve_root_objective(
            model, e, w_c, s_c, lp_c, t2, cid,
            tail=model.tail, nu=nu, em_steps=em_steps, prior_scale=prior_scale,
            mix_left_only=mix_left_only,
        )
        tot_nll += float(res.nll_mean)
        n_g += 1
    return tot_nll / max(n_g, 1)


# ---------------------------------------------------------------------------
# Zero-NN Robust Baselines (Root-Mean, Hierarchical Root+F+FC Core-Mean)
# ---------------------------------------------------------------------------

def _robust_shrunk_root_mean(
    r_obs: torch.Tensor,
    d0_obs: torch.Tensor,
    sigma_root: float,
    tail: str,
    nu: float,
    mu_b: float,
    sb: float,
    p_blunder: float,
    em_steps: int,
    mix_left_only: bool = False,
) -> float:
    """0-NN shrunk robust per-root mean shift."""
    W0 = r_obs.new_zeros((len(r_obs), 0))
    sr = r_obs.new_tensor(sigma_root)
    if tail == "gauss":
        res = woodbury_gauss_root(r_obs, W0, d0_obs, core_id=None, sigma_core=None, sigma_root=sr)
    elif tail == "student_t":
        res = woodbury_student_t_root(
            r_obs, W0, d0_obs, nu=nu, core_id=None, sigma_core=None, sigma_root=sr,
            em_steps=em_steps, median_init=True,
        )
    else:
        s2 = (d0_obs * 0.5).clamp(min=1e-6)
        tau2 = (d0_obs * 0.5).clamp(min=1e-6)
        lp = r_obs.new_tensor(math.log(p_blunder / (1.0 - p_blunder)))
        res = woodbury_mixture_root(
            r_obs, W0, s2, tau2, lp, r_obs.new_tensor(mu_b), r_obs.new_tensor(sb),
            core_id=None, sigma_core=None, sigma_root=sr, em_steps=em_steps,
            left_only=mix_left_only,
        )
    return float(res.theta_hat[0].item()) * sigma_root


def _robust_shrunk_hier_core(
    r_obs: torch.Tensor,
    d0_obs: torch.Tensor,
    core_obs: torch.Tensor,
    f_obs: torch.Tensor,
    core_all: torch.Tensor,
    f_all: torch.Tensor,
    sigma_root: float,
    sigma_f: float,
    sigma_core: float,
    tail: str,
    nu: float,
    mu_b: float,
    sb: float,
    p_blunder: float,
    em_steps: int,
    core_min_obs: int = 3,
    asym_guard: bool = True,
    mix_left_only: bool = False,
) -> torch.Tensor:
    """0-NN hierarchical Root + Fates(F) + Core(FC) robust Bayesian shrinkage
    with optional asymmetric Case D1/D2 guard (#451, #453)."""
    dev, dtype = r_obs.device, r_obs.dtype
    uniq_f, inv_f, cnt_f = torch.unique(f_obs, return_inverse=True, return_counts=True)
    uniq_c, inv_c, cnt_c = torch.unique(core_obs, return_inverse=True, return_counts=True)
    n_obs_cores = len(uniq_c)
    sr = torch.tensor(sigma_root, device=dev, dtype=dtype)
    sc = torch.tensor(sigma_core, device=dev, dtype=dtype)
    m_all = len(core_all)

    # Case D2 guard (#451/#452): when all evidence sits in < 2 Cores, Root vs Core is
    # unidentifiable -> eta_core = eta_f = 0, observed Core gets theta_root, unobserved gets min(theta_root, 0).
    if asym_guard and n_obs_cores < 2:
        root_sh = _robust_shrunk_root_mean(
            r_obs, d0_obs, sigma_root, tail, nu, mu_b, sb, p_blunder, em_steps,
            mix_left_only=mix_left_only,
        )
        pred = torch.full((m_all,), min(root_sh, 0.0), device=dev, dtype=dtype)
        if n_obs_cores == 1:
            pred[core_all == int(uniq_c[0].item())] = root_sh
        return pred

    # Represent Root + F as columns of W (small: 1 + n_f_obs <= ~12), and FC as block-diagonal core_etf
    n_f = len(uniq_f)
    W_obs = torch.zeros((len(r_obs), n_f), device=dev, dtype=dtype)
    W_obs.scatter_(1, inv_f[:, None], sigma_f)

    if tail == "gauss":
        res = woodbury_gauss_root(r_obs, W_obs, d0_obs, core_id=inv_c, sigma_core=sc, sigma_root=sr)
    elif tail == "student_t":
        res = woodbury_student_t_root(
            r_obs, W_obs, d0_obs, nu=nu, core_id=inv_c, sigma_core=sc, sigma_root=sr,
            em_steps=em_steps, singleton_core_marg=asym_guard,
        )
    else:
        s2 = (d0_obs * 0.5).clamp(min=1e-6)
        tau2 = (d0_obs * 0.5).clamp(min=1e-6)
        lp = torch.tensor(math.log(p_blunder / (1.0 - p_blunder)), device=dev, dtype=dtype)
        res = woodbury_mixture_root(
            r_obs, W_obs, s2, tau2, lp,
            torch.tensor(mu_b, device=dev, dtype=dtype),
            torch.tensor(sb, device=dev, dtype=dtype),
            core_id=inv_c, sigma_core=sc, sigma_root=sr, em_steps=em_steps,
            left_only=mix_left_only,
        )

    # Map predictions onto eval children with Case D1 asymmetric core_min guard (#453)
    pred = torch.full((m_all,), float(res.theta_hat[0].item()) * sigma_root, device=dev, dtype=dtype)
    f_vals = res.theta_hat[1:] * sigma_f
    for i, fv in enumerate(uniq_f.tolist()):
        val_f = float(f_vals[i].item())
        if asym_guard and int(cnt_f[i].item()) < core_min_obs:
            val_f = min(val_f, 0.0)
        pred[f_all == fv] += val_f
    if res.eta_core is not None:
        for i, cv in enumerate(uniq_c.tolist()):
            val_c = float(res.eta_core[i].item())
            if asym_guard and int(cnt_c[i].item()) < core_min_obs:
                val_c = min(val_c, 0.0)
            pred[core_all == cv] += val_c
    return pred


# ---------------------------------------------------------------------------
# Strict Out-Of-Sample Evaluator (Random-k + PUCT-Order + 6 Baselines + Dump)
# ---------------------------------------------------------------------------

def _ranking_metrics(pred_v: np.ndarray, true_q: np.ndarray) -> Dict[str, float]:
    """Compute MSE, centered MSE (cMSE), Top-1 Regret, Top-3 Regret, NDCG@5, Pairwise AUC."""
    n = len(true_q)
    err = pred_v - true_q
    mse = float(np.mean(err * err))
    err_c = (pred_v - pred_v.mean()) - (true_q - true_q.mean())
    cmse = float(np.mean(err_c * err_c))

    q_best = float(true_q.max())
    order_p = np.argsort(-pred_v)
    reg1 = q_best - float(true_q[order_p[0]])
    reg3 = q_best - float(true_q[order_p[: min(3, n)]].max())

    # NDCG@5 using non-negative gain (Q - Q_min)
    k_ndcg = min(5, n)
    gain = np.maximum(true_q - float(true_q.min()), 0.0)
    disc = 1.0 / np.log2(np.arange(2, k_ndcg + 2, dtype=np.float64))
    dcg = float(np.sum(gain[order_p[:k_ndcg]] * disc))
    idcg = float(np.sum(np.sort(gain)[::-1][:k_ndcg] * disc))
    ndcg5 = dcg / idcg if idcg > 1e-12 else 1.0

    # Pairwise AUC on pairs separated by > 0.02 in Q
    dq = true_q[:, None] - true_q[None, :]
    dp = pred_v[:, None] - pred_v[None, :]
    mask = dq > 0.02
    n_pairs = int(mask.sum())
    if n_pairs > 0:
        auc = float((dp[mask] > 0).mean() + 0.5 * (dp[mask] == 0).mean())
    else:
        auc = float("nan")

    return {
        "mse": mse,
        "cmse": cmse,
        "reg1": reg1,
        "reg3": reg3,
        "ndcg5": ndcg5,
        "auc": auc,
    }


@torch.no_grad()
def predict_all_heads(model: FactorHead, ds: FactorDataset, dev: torch.device, batch_kids: int = 4096):
    """Run trained `FactorHead` once across every child in `ds`."""
    model.eval()
    m = ds.num_kids
    b_out = np.empty(m, dtype=np.float32)
    w_out = np.empty((m, model.dim), dtype=np.float32)
    s_out = np.empty(m, dtype=np.float32)
    lp_out = np.empty(m, dtype=np.float32)
    for a in range(0, m, batch_kids):
        x = ds.feats[a : min(m, a + batch_kids)].to(dev, dtype=torch.float32)
        bc, wc, sc, lpc = model(x)
        b_out[a : a + len(bc)] = bc.cpu().numpy()
        if model.dim > 0:
            w_out[a : a + len(bc)] = wc.cpu().numpy()
        s_out[a : a + len(bc)] = sc.cpu().numpy()
        lp_out[a : a + len(bc)] = lpc.cpu().numpy()
    return b_out, w_out, s_out, lp_out


def evaluate_factor_model(
    model: FactorHead,
    val_ds: FactorDataset,
    transform: ValueTransform,
    dn_cfg: DriftNoiseConfig,
    dev: torch.device,
    nu: float = 3.5,
    em_steps: int = 8,
    prior_scale: float = 1.0,
    eval_min_visits: float = 16.0,
    random_ks: Sequence[int] = (3, 8, 16, 32),
    puct_ks: Sequence[int] = (5, 10, 20, 40),
    puct_order: str = "energy",
    energy_v_lam: float = 0.035,
    puct_energy_w: float = 0.035,
    core_min_obs: int = 3,
    asym_guard: bool = True,
    mix_left_only: bool = False,
    eval_zero_b: bool = False,
    n_boot: int = 2000,
    seed: int = 1234,
    dump_cases_path: Optional[str] = None,
    dump_cases_n: int = 24,
    dump_sources: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> Dict[str, dict]:
    """Comprehensive strict out-of-sample evaluation across Random-k and PUCT-order protocols."""
    b_all, w_all, s_all, lp_all = predict_all_heads(model, val_ds, dev)
    if eval_zero_b:
        b_all = np.zeros_like(b_all)
    g_v0_all = transform.fwd_np(val_ds.v0)
    g_q_all = transform.fwd_np(val_ds.q)
    beta_all = dn_cfg.beta_torch(torch.from_numpy(val_ds.visits)).numpy()
    tau2_all = dn_cfg.tau2_torch(torch.from_numpy(val_ds.visits)).numpy()

    scales = transform.default_scales()
    base_s0 = scales["init_s"]
    base_sr = scales["sigma_root"]
    base_sf = scales["sigma_fates"]
    base_sc = scales["sigma_core"]
    base_mub = float(model.mu_b.detach().cpu()) if model.tail == "mixture" else scales["mu_b"]
    base_sb = float(model.sb.detach().cpu()) if model.tail == "mixture" else scales["sb"]
    base_p = 0.04

    sc_t = model.sigma_core.detach().cpu() if model.core_etf and model.sigma_core is not None else None
    sr_t = model.sigma_root.detach().cpu() if model.root_etf and model.sigma_root is not None else None
    mub_t = model.mu_b.detach().cpu()
    sb_t = model.sb.detach().cpu()
    e_lam_model = float(model.energy_lam.detach().cpu()) if model.anchor_energy else 0.0

    methods = [
        "raw_v0",
        "root_mean",
        "core_mean",
        "energy_cpew",
        "core_plus_energy",
        "factor_head",
        "factor_plus_energy",
    ]

    def _run_root_predictions(
        lo: int,
        hi: int,
        obs_local: np.ndarray,
        eval_local: np.ndarray,
    ) -> Tuple[Dict[str, np.ndarray], dict]:
        """Fit all baselines + FactorHead strictly on `obs_local` and predict on `eval_local`."""
        v0_g = val_ds.v0[lo:hi]
        ze_g = val_ds.z_e[lo:hi]
        gv0_g = g_v0_all[lo:hi]
        gq_g = g_q_all[lo:hi]
        bt_g = beta_all[lo:hi]
        t2_g = tau2_all[lo:hi]
        cid_g = val_ds.core_id[lo:hi]
        fid_g = val_ds.f_id[lo:hi]

        b_g = b_all[lo:hi]
        w_g = w_all[lo:hi]
        s_g = s_all[lo:hi]
        lp_g = lp_all[lo:hi]

        # Drift of eval kids (added back so predictions match target Q(n_eval) currency, #444 P2 #1)
        bt_eval = bt_g[eval_local]

        # Drift-corrected residuals over raw g(v0) for zero-NN baselines
        r_obs = torch.from_numpy((gq_g[obs_local] - bt_g[obs_local]) - gv0_g[obs_local])
        d0_obs = torch.from_numpy(base_s0 ** 2 + t2_g[obs_local])
        cid_obs = torch.from_numpy(cid_g[obs_local].astype(np.int64))
        fid_obs = torch.from_numpy(fid_g[obs_local].astype(np.int64))
        cid_eval = torch.from_numpy(cid_g[eval_local].astype(np.int64))
        fid_eval = torch.from_numpy(fid_g[eval_local].astype(np.int64))

        # (a) raw v0
        pred_raw = v0_g[eval_local].copy()

        # (b) shrunk robust root mean
        root_shift = _robust_shrunk_root_mean(
            r_obs, d0_obs, base_sr, model.tail, nu, base_mub, base_sb, base_p, em_steps,
            mix_left_only=mix_left_only,
        )
        pred_root = transform.inv_np(gv0_g[eval_local] + root_shift + bt_eval)

        # (c) shrunk robust hierarchical Root + F + Core(FC) with D1/D2 asymmetric guard
        core_shift_eval = _robust_shrunk_hier_core(
            r_obs, d0_obs, cid_obs, fid_obs, cid_eval, fid_eval,
            base_sr, base_sf, base_sc, model.tail, nu, base_mub, base_sb, base_p, em_steps,
            core_min_obs=core_min_obs, asym_guard=asym_guard, mix_left_only=mix_left_only,
        ).numpy()
        pred_core = transform.inv_np(gv0_g[eval_local] + core_shift_eval + bt_eval)

        # (d) raw v0 + energy_v_lam * z_C(E)
        pred_energy = np.clip(v0_g[eval_local] + energy_v_lam * ze_g[eval_local], 0.0, 1.0)

        # (c+d) Core-mean + energy_v_lam * z_C(E)
        pred_core_energy = np.clip(pred_core + energy_v_lam * ze_g[eval_local], 0.0, 1.0)

        # (e) Our FactorHead (strictly conditioned on obs_local only!)
        mu0_obs = gv0_g[obs_local] + b_g[obs_local] + e_lam_model * ze_g[obs_local]
        e_obs = torch.from_numpy((gq_g[obs_local] - bt_g[obs_local]) - mu0_obs)
        w_obs_t = torch.from_numpy(w_g[obs_local])
        s_obs_t = torch.from_numpy(s_g[obs_local])
        lp_obs_t = torch.from_numpy(lp_g[obs_local])
        t2_obs_t = torch.from_numpy(t2_g[obs_local])

        uniq_c, inv_c, cnt_c = torch.unique(cid_obs, return_inverse=True, return_counts=True)
        n_obs_cores = len(uniq_c)
        c_lookup = {int(cv): i for i, cv in enumerate(uniq_c.tolist())}
        cid_eval_mapped = torch.tensor(
            [c_lookup.get(int(cv), -1) for cv in cid_g[eval_local].tolist()], dtype=torch.long
        )
        # Case D2 guard (#451): disable Core ETF when all evidence sits in < 2 Cores
        use_core_here = model.core_etf and (not asym_guard or n_obs_cores >= 2)

        if model.tail == "gauss":
            res = woodbury_gauss_root(
                e_obs, w_obs_t, s_obs_t ** 2 + t2_obs_t,
                core_id=(inv_c if use_core_here else None),
                sigma_core=(sc_t if use_core_here else None),
                sigma_root=sr_t, prior_scale=prior_scale,
            )
        elif model.tail == "student_t":
            res = woodbury_student_t_root(
                e_obs, w_obs_t, s_obs_t ** 2 + t2_obs_t, nu=nu,
                core_id=(inv_c if use_core_here else None),
                sigma_core=(sc_t if use_core_here else None),
                sigma_root=sr_t, prior_scale=prior_scale, em_steps=em_steps,
                singleton_core_marg=(asym_guard and use_core_here),
            )
        else:
            res = woodbury_mixture_root(
                e_obs, w_obs_t, s_obs_t ** 2, t2_obs_t, lp_obs_t, mub_t, sb_t,
                core_id=(inv_c if use_core_here else None),
                sigma_core=(sc_t if use_core_here else None),
                sigma_root=sr_t, prior_scale=prior_scale, em_steps=em_steps,
                left_only=mix_left_only,
            )

        # Apply asymmetric D1/D2 guard to FactorHead's hierarchical (root, core) components
        eta_use = res.eta_core
        if asym_guard and use_core_here and eta_use is not None:
            eta_use = eta_use.clone()
            for i in range(len(uniq_c)):
                if int(cnt_c[i].item()) < core_min_obs:
                    eta_use[i] = torch.clamp(eta_use[i], max=0.0)

        w_eval_t = torch.from_numpy(w_g[eval_local])
        if asym_guard and model.root_etf and sr_t is not None and n_obs_cores < 2:
            # Observed Core gets theta_root, unobserved Cores get min(theta_root, 0) + continuous w_eval @ theta_w
            root_term = float(res.theta_hat[0].item()) * float(sr_t.item())
            w_part = (w_eval_t @ res.theta_hat[1:]) if w_eval_t.shape[1] > 0 else w_eval_t.new_zeros(len(eval_local))
            root_vec = torch.where(
                cid_eval_mapped >= 0,
                w_part.new_full((len(eval_local),), root_term),
                w_part.new_full((len(eval_local),), min(root_term, 0.0)),
            )
            shift_eval = (root_vec + w_part).numpy()
        else:
            shift_eval = predict_unvisited_from_posterior(
                w_eval_t,
                cid_eval_mapped if use_core_here else None,
                res.theta_hat,
                eta_use,
                sigma_root=sr_t,
            ).numpy()

        mu0_eval = gv0_g[eval_local] + b_g[eval_local] + e_lam_model * ze_g[eval_local]
        pred_factor = transform.inv_np(mu0_eval + shift_eval + bt_eval)
        if model.anchor_energy:
            pred_factor_energy = pred_factor.copy()
        else:
            pred_factor_energy = np.clip(pred_factor + energy_v_lam * ze_g[eval_local], 0.0, 1.0)

        preds = {
            "raw_v0": pred_raw,
            "root_mean": pred_root,
            "core_mean": pred_core,
            "energy_cpew": pred_energy,
            "core_plus_energy": pred_core_energy,
            "factor_head": pred_factor,
            "factor_plus_energy": pred_factor_energy,
        }
        diag = {
            "theta_hat": res.theta_hat.detach().cpu().numpy().tolist(),
            "eta_core": (
                {int(uniq_c[i].item()): float(eta_use[i].item()) for i in range(len(uniq_c))}
                if eta_use is not None
                else {}
            ),
            "gamma_blunder": res.gamma_blunder.detach().cpu().numpy().tolist(),
            "weights": res.weights.detach().cpu().numpy().tolist(),
            "root_shift": root_shift,
        }
        return preds, diag

    results: Dict[str, dict] = {"random_k": {}, "puct_order": {}}
    case_records: List[dict] = []

    # ------------------------------------------------------------------
    # Protocol 1: Random-k observed verified siblings -> score remaining verified
    # ------------------------------------------------------------------
    for k in random_ks:
        agg = {m: [] for m in methods}
        n_roots_used = 0
        for g in range(val_ds.num_roots):
            lo, hi = int(val_ds.root_off[g]), int(val_ds.root_off[g + 1])
            vis = val_ds.visits[lo:hi]
            ver = np.flatnonzero(vis >= eval_min_visits)
            if len(ver) < k + 3:
                continue
            rng_g = np.random.default_rng(seed + g * 997 + k * 31)
            perm = rng_g.permutation(len(ver))
            obs_loc = ver[perm[:k]]
            eval_loc = ver[perm[k:]]
            true_q = val_ds.q[lo:hi][eval_loc]
            if float(true_q.std()) < 1e-6:
                continue
            preds, _ = _run_root_predictions(lo, hi, obs_loc, eval_loc)
            for m in methods:
                agg[m].append(_ranking_metrics(preds[m], true_q))
            n_roots_used += 1

        results["random_k"][str(k)] = _summarize_agg(agg, n_roots_used, n_boot=n_boot, seed=seed + k)

    # ------------------------------------------------------------------
    # Protocol 2: Realistic PUCT-order arrival (reveal top-k by v0 or v0+puct_energy_w*z_C(E))
    # ------------------------------------------------------------------
    dump_candidates: List[Tuple[float, int, dict]] = []
    for k in puct_ks:
        agg = {m: [] for m in methods}
        n_roots_used = 0
        for g in range(val_ds.num_roots):
            lo, hi = int(val_ds.root_off[g]), int(val_ds.root_off[g + 1])
            vis = val_ds.visits[lo:hi]
            v0_g = val_ds.v0[lo:hi]
            ze_g = val_ds.z_e[lo:hi]
            # Consider all searched children (n >= 2) ordered by live initial PUCT prior
            cand = np.flatnonzero(vis >= 2.0)
            if len(cand) < k + 3:
                continue
            if puct_order == "v0":
                score_init = v0_g[cand]
            else:
                score_init = v0_g[cand] + puct_energy_w * ze_g[cand]
            ord_c = cand[np.argsort(-score_init)]
            obs_loc = ord_c[:k]
            rem_loc = ord_c[k:]
            # Evaluate on remaining unrevealed VERIFIED siblings (n >= eval_min_visits)
            eval_loc = rem_loc[vis[rem_loc] >= eval_min_visits]
            if len(eval_loc) < 3:
                continue
            true_q = val_ds.q[lo:hi][eval_loc]
            if float(true_q.std()) < 1e-6:
                continue

            preds, diag = _run_root_predictions(lo, hi, obs_loc, eval_loc)
            rm_by_m = {}
            for m in methods:
                rm = _ranking_metrics(preds[m], true_q)
                agg[m].append(rm)
                rm_by_m[m] = rm
            n_roots_used += 1

            # Collect rich case candidates at k = 10 (or first available puct_k) for --dump-cases
            if dump_cases_path is not None and k == (10 if 10 in puct_ks else puct_ks[0]):
                reg_gain = rm_by_m["raw_v0"]["reg1"] - rm_by_m["factor_head"]["reg1"]
                max_gam = max(diag["gamma_blunder"]) if diag["gamma_blunder"] else 0.0
                dump_candidates.append((reg_gain, g, {"k": k, "obs": obs_loc, "eval": eval_loc, "preds": preds, "diag": diag, "metrics": rm_by_m, "max_gam": max_gam}))

        results["puct_order"][str(k)] = _summarize_agg(agg, n_roots_used, n_boot=n_boot, seed=seed + 1000 + k)

    if verbose:
        _print_eval_tables(results, methods, eval_min_visits, puct_order, energy_v_lam)

    # ------------------------------------------------------------------
    # Export detailed case JSON for @factor-cases
    # ------------------------------------------------------------------
    if dump_cases_path is not None and dump_candidates:
        # Select an informative mix: top wins, highest blunder gamma, and worst failures!
        n_sel = min(dump_cases_n, len(dump_candidates))
        by_gain = sorted(dump_candidates, key=lambda t: t[0], reverse=True)
        by_blunder = sorted(dump_candidates, key=lambda t: t[2]["max_gam"], reverse=True)
        picked_g: List[int] = []
        picked_entries: List[Tuple[str, int, dict]] = []

        def _take(pool, label, quota):
            cnt = 0
            for _, g, info in pool:
                if g in picked_g:
                    continue
                picked_g.append(g)
                picked_entries.append((label, g, info))
                cnt += 1
                if cnt >= quota or len(picked_entries) >= n_sel:
                    break

        q_win = max(1, n_sel // 3)
        q_blun = max(1, n_sel // 3)
        q_fail = max(1, n_sel - q_win - q_blun)
        # First pin any explicitly requested real positions (e.g. @factor-cases A1..D3)
        if dump_sources:
            src_pats = [s.strip() for s in dump_sources if s.strip()]
            for _, g, info in by_gain:
                src_g = val_ds.root_source[g] if g < len(val_ds.root_source) else f"root#{g}"
                if any(pat in src_g for pat in src_pats) and g not in picked_g:
                    picked_g.append(g)
                    picked_entries.append(("pinned", g, info))
        _take(by_gain, "win", q_win)
        _take(by_blunder, "blunder", q_blun)
        _take(list(reversed(by_gain)), "hard_or_fail", q_fail)
        _take(by_gain, "extra", n_sel - len(picked_entries))

        for tag, g, info in picked_entries:
            lo, hi = int(val_ds.root_off[g]), int(val_ds.root_off[g + 1])
            n_kids = hi - lo
            # Include all obs + eval kids (plus top-32 by visits) compactly
            keep_idx = np.unique(
                np.concatenate(
                    [
                        info["obs"],
                        info["eval"],
                        np.argsort(-val_ds.visits[lo:hi])[: min(32, n_kids)],
                    ]
                )
            )
            # Run trajectories across k in puct_ks for all keep_idx children!
            vis = val_ds.visits[lo:hi]
            v0_g = val_ds.v0[lo:hi]
            ze_g = val_ds.z_e[lo:hi]
            cand = np.flatnonzero(vis >= 2.0)
            score_init = v0_g[cand] if puct_order == "v0" else (v0_g[cand] + puct_energy_w * ze_g[cand])
            ord_c = cand[np.argsort(-score_init)]
            trajectories = {}
            for kk in puct_ks:
                if len(ord_c) <= kk:
                    continue
                obs_k = ord_c[:kk]
                preds_k, diag_k = _run_root_predictions(lo, hi, obs_k, keep_idx)
                trajectories[str(kk)] = {
                    "observed_child_ids": obs_k.tolist(),
                    "theta_hat": diag_k["theta_hat"],
                    "eta_core": diag_k["eta_core"],
                    "gamma_blunder": diag_k["gamma_blunder"],
                    "weights": diag_k["weights"],
                    "pred_raw_v0": preds_k["raw_v0"].tolist(),
                    "pred_root_mean": preds_k["root_mean"].tolist(),
                    "pred_core_mean": preds_k["core_mean"].tolist(),
                    "pred_energy": preds_k["energy_cpew"].tolist(),
                    "pred_factor": preds_k["factor_head"].tolist(),
                    "pred_factor_energy": preds_k["factor_plus_energy"].tolist(),
                }

            kids_json = []
            for loc in keep_idx.tolist():
                gi = lo + loc
                rec_k = {
                    "local_idx": loc,
                    "core_id": int(val_ds.core_id[gi]),
                    "f_id": int(val_ds.f_id[gi]),
                    "v0": float(val_ds.v0[gi]),
                    "E": float(val_ds.e_base[gi]),
                    "z_E": float(val_ds.z_e[gi]),
                    "Q": float(val_ds.q[gi]),
                    "n": float(val_ds.visits[gi]),
                    "b_c": float(b_all[gi]),
                    "w_c": w_all[gi].tolist(),
                    "s_c": float(s_all[gi]),
                    "p_blunder": float(1.0 / (1.0 + math.exp(-lp_all[gi]))),
                }
                if val_ds.raw_child_act is not None and val_ds.raw_child_cnt is not None:
                    na = int(val_ds.raw_child_cnt[gi])
                    rec_k["active"] = val_ds.raw_child_act[gi, :na].tolist()
                    rec_k["scalars"] = val_ds.raw_child_scal[gi].tolist()
                kids_json.append(rec_k)

            root_entry = {
                "case_tag": tag,
                "root_idx": int(g),
                "source": val_ds.root_source[g] if g < len(val_ds.root_source) else f"root#{g}",
                "root_q": float(val_ds.root_q[g]),
                "n_kids_total": int(n_kids),
                "n_ver_eval": int((vis >= eval_min_visits).sum()),
                "regret1_before": float(info["metrics"]["raw_v0"]["reg1"]),
                "regret1_after_factor": float(info["metrics"]["factor_head"]["reg1"]),
                "regret1_after_core": float(info["metrics"]["core_mean"]["reg1"]),
                "max_gamma_blunder": float(info["max_gam"]),
                "children_indices": keep_idx.tolist(),
                "children": kids_json,
                "trajectories": trajectories,
            }
            if val_ds.raw_root_act is not None and val_ds.raw_root_cnt is not None:
                na = int(val_ds.raw_root_cnt[g])
                root_entry["root_active"] = val_ds.raw_root_act[g, :na].tolist()
                root_entry["root_scalars"] = val_ds.raw_root_scal[g].tolist()
            case_records.append(root_entry)

        os.makedirs(os.path.dirname(os.path.abspath(dump_cases_path)), exist_ok=True)
        payload = {
            "meta": {
                "transform": transform.kind,
                "tail": model.tail,
                "dim": model.dim,
                "arch": model.arch,
                "feat_mode": val_ds.feat_mode,
                "core_mode": val_ds.core_mode,
                "core_etf": model.core_etf,
                "root_etf": model.root_etf,
                "anchor_energy": model.anchor_energy,
                "scalar_b": model.scalar_b,
                "mix_left_only": mix_left_only,
                "eval_zero_b": eval_zero_b,
                "energy_v_lam": energy_v_lam,
                "puct_energy_w": puct_energy_w,
                "puct_order": puct_order,
                "eval_min_visits": eval_min_visits,
                "sigma_obs": dn_cfg.sigma_obs,
                "tau_gamma": dn_cfg.tau_gamma,
                "mu_b": float(model.mu_b.detach().cpu()),
                "sb": float(model.sb.detach().cpu()),
                "sigma_core": float(model.sigma_core.detach().cpu()) if model.sigma_core is not None else 0.0,
                "sigma_root": float(model.sigma_root.detach().cpu()) if model.sigma_root is not None else 0.0,
            },
            "summary": results,
            "cases": case_records,
        }
        with open(dump_cases_path, "w") as f:
            json.dump(payload, f, indent=1)
        if verbose:
            print(f"Dumped {len(case_records)} detailed cases to {dump_cases_path}", flush=True)

    return results


def _paired_bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI on mean(vals_a - vals_b), filtering non-finite pairs."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = a[ok] - b[ok]
    n = len(diff)
    if n == 0:
        return {"mean": float("nan"), "lo95": float("nan"), "hi95": float("nan"), "n": 0}
    mean_d = float(diff.mean())
    if n == 1 or n_boot <= 0:
        return {"mean": mean_d, "lo95": mean_d, "hi95": mean_d, "n": n}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": mean_d, "lo95": float(lo), "hi95": float(hi), "n": n}


def _summarize_agg(
    agg: Dict[str, List[Dict[str, float]]],
    n_roots: int,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    out: Dict[str, dict] = {"n_roots": n_roots}
    for m, rows in agg.items():
        if not rows:
            out[m] = {k: float("nan") for k in ("mse", "cmse", "reg1", "reg3", "ndcg5", "auc")}
            continue
        res = {}
        for k in ("mse", "cmse", "reg1", "reg3", "ndcg5", "auc"):
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            res[k] = float(vals.mean()) if len(vals) > 0 else float("nan")
        out[m] = res

    # Paired-bootstrap 95% CIs for (factor_head - core_mean) & (factor_plus_energy - core_plus_energy)
    paired_ci: Dict[str, dict] = {}
    for pair_name, ma, mb in [
        ("factor_vs_core", "factor_head", "core_mean"),
        ("factorE_vs_coreE", "factor_plus_energy", "core_plus_energy"),
    ]:
        rows_a = agg.get(ma, [])
        rows_b = agg.get(mb, [])
        if len(rows_a) == len(rows_b) and len(rows_a) > 0:
            pdict = {}
            for mi, mk in enumerate(("mse", "reg1", "reg3", "auc")):
                va = np.array([r[mk] for r in rows_a], dtype=np.float64)
                vb = np.array([r[mk] for r in rows_b], dtype=np.float64)
                pdict[mk] = _paired_bootstrap_ci(va, vb, n_boot=n_boot, seed=seed + mi * 97 + (0 if ma == "factor_head" else 503))
            paired_ci[pair_name] = pdict
    out["paired_ci"] = paired_ci
    return out


def _print_eval_tables(
    results: dict,
    methods: Sequence[str],
    eval_min_visits: float,
    puct_order: str,
    energy_v_lam: float = 0.035,
) -> None:
    for proto, label in [
        ("random_k", f"RANDOM-k OBSERVED SIBLINGS (eval on held-out n >= {eval_min_visits:.0f}, energy_w={energy_v_lam:.3f})"),
        ("puct_order", f"PUCT-ORDER ARRIVAL ({puct_order}) (eval on remaining n >= {eval_min_visits:.0f}, energy_w={energy_v_lam:.3f})"),
    ]:
        print(f"\n=== {label} ===")
        for k_str, stats in results[proto].items():
            nr = stats["n_roots"]
            print(f"  k={k_str} (roots={nr}):")
            print(f"    {'Method':<20} {'MSE(1e-3)':>10} {'cMSE(1e-3)':>11} {'Top1Reg%':>9} {'Top3Reg%':>9} {'NDCG@5':>8} {'AUC':>7}")
            for m in methods:
                s = stats[m]
                print(
                    f"    {m:<20} {s['mse']*1e3:10.4f} {s['cmse']*1e3:11.4f} "
                    f"{s['reg1']*100:9.3f} {s['reg3']*100:9.3f} {s['ndcg5']:8.4f} {s['auc']:7.4f}"
                )
            pci = stats.get("paired_ci", {})
            if pci and nr >= 2:
                for pname, plabel in [
                    ("factor_vs_core", "d(factor - core)    "),
                    ("factorE_vs_coreE", "d(factor+E - core+E)"),
                ]:
                    pd = pci.get(pname)
                    if not pd:
                        continue
                    def _fmt(key, scale, prec):
                        c = pd[key]
                        return f"{c['mean']*scale:+.{prec}f} [{c['lo95']*scale:+.{prec}f},{c['hi95']*scale:+.{prec}f}]"
                    print(
                        f"    95%CI {plabel}: "
                        f"MSE(1e-3) {_fmt('mse', 1e3, 3)} | "
                        f"R1% {_fmt('reg1', 100.0, 3)} | "
                        f"R3% {_fmt('reg3', 100.0, 3)} | "
                        f"AUC {_fmt('auc', 1.0, 4)}"
                    )


# ---------------------------------------------------------------------------
# Mandatory CPU Unit Tests (`--run-tests`)
# ---------------------------------------------------------------------------

def _naive_mvn_nll(
    e: torch.Tensor,
    W: torch.Tensor,
    d: torch.Tensor,
    core_id: Optional[torch.Tensor] = None,
    sigma_core: Optional[torch.Tensor] = None,
    sigma_root: Optional[torch.Tensor] = None,
    prior_scale: float = 1.0,
) -> torch.Tensor:
    m = len(e)
    Sigma = torch.diag(d) + (1.0 / float(prior_scale)) * (W @ W.transpose(0, 1))
    if sigma_root is not None and float(sigma_root.detach()) > 0.0:
        Sigma = Sigma + (sigma_root ** 2) * torch.ones((m, m), dtype=e.dtype, device=e.device)
    if core_id is not None and sigma_core is not None and float(sigma_core.detach()) > 0.0:
        n_c = int(core_id.max().item()) + 1
        Z = F.one_hot(core_id, num_classes=n_c).to(dtype=e.dtype)
        Sigma = Sigma + (sigma_core ** 2) * (Z @ Z.transpose(0, 1))
    dist = torch.distributions.MultivariateNormal(torch.zeros_like(e), covariance_matrix=Sigma)
    return -dist.log_prob(e)


def run_unit_tests(model_dir: Optional[str] = None, smoke_data: Optional[str] = None) -> None:
    """Verify all 4 core invariants on CPU:
    (1) Exact Woodbury NLL + grads vs naive M x M MultivariateNormal (< 1e-5)
    (2) Exact LOO formula vs explicit M-loop leave-one-out conditioning (< 1e-5)
    (3) Student-t & left-skewed Normal+Blunder mixture dissociate a -2.0 single-child
        blunder while shifting theta_hat cleanly when 4 siblings drop together
    (4) 1-epoch end-to-end CPU smoke run on 20 real gen1468/t1e roots + eval + dump-cases!
    """
    print("Running Factor Lab CPU Unit Tests...", flush=True)
    torch.manual_seed(42)

    # Test 0: ValueTransform round-trip invertibility across v / logit / probit
    v_probe = torch.linspace(0.05, 0.95, 19, dtype=torch.float64)
    for tname in ("v", "logit", "probit"):
        tf_t = ValueTransform(tname, clip_eps=0.01)
        rt = tf_t.inv_torch(tf_t.fwd_torch(v_probe))
        err_rt = float((rt - v_probe).abs().max())
        assert err_rt < 1e-6, f"Transform {tname} round-trip error {err_rt}"
    print("  [PASS] Test 0 (ValueTransform v/logit/probit round-trip): max_err < 1e-6")

    # ------------------------------------------------------------------
    # Test 1: Woodbury NLL + Autograd Gradients vs Naive MultivariateNormal
    # ------------------------------------------------------------------
    for cfg_name, use_core, use_root, m, d_dim, ps in [
        ("gauss_only", False, False, 17, 4, 1.0),
        ("gauss_core_etf", True, False, 23, 5, 1.0),
        ("gauss_root_and_core_etf", True, True, 31, 6, 1.0),
        ("gauss_root_core_ps35", True, True, 25, 4, 3.5),
        ("gauss_d0_core_root", True, True, 15, 0, 2.0),
    ]:
        e = torch.randn(m, dtype=torch.float64, requires_grad=True)
        W = (0.3 * torch.randn(m, d_dim, dtype=torch.float64)).detach().requires_grad_(True)
        d_vec = (0.05 + 0.3 * torch.rand(m, dtype=torch.float64)).detach().requires_grad_(True)
        core_id = torch.randint(0, 5, (m,)) if use_core else None
        sc = torch.tensor(0.25, dtype=torch.float64, requires_grad=True) if use_core else None
        sr = torch.tensor(0.35, dtype=torch.float64, requires_grad=True) if use_root else None

        res = woodbury_gauss_root(e, W, d_vec, core_id=core_id, sigma_core=sc, sigma_root=sr, prior_scale=ps)
        nll_wb = res.nll_sum

        e2 = e.detach().clone().requires_grad_(True)
        W2 = W.detach().clone().requires_grad_(True)
        d2 = d_vec.detach().clone().requires_grad_(True)
        sc2 = sc.detach().clone().requires_grad_(True) if sc is not None else None
        sr2 = sr.detach().clone().requires_grad_(True) if sr is not None else None
        nll_mvn = _naive_mvn_nll(e2, W2, d2, core_id=core_id, sigma_core=sc2, sigma_root=sr2, prior_scale=ps)

        diff = abs(float(nll_wb.detach()) - float(nll_mvn.detach()))
        assert diff < 1e-5, f"Test 1 ({cfg_name}) NLL mismatch: {diff}"

        nll_wb.backward()
        nll_mvn.backward()
        ge = float((e.grad - e2.grad).abs().max())
        gd = float((d_vec.grad - d2.grad).abs().max())
        gw = float((W.grad - W2.grad).abs().max()) if d_dim > 0 else 0.0
        gsc = float((sc.grad - sc2.grad).abs().max()) if sc is not None else 0.0
        gsr = float((sr.grad - sr2.grad).abs().max()) if sr is not None else 0.0
        assert max(ge, gd, gw, gsc, gsr) < 1e-5, f"Test 1 ({cfg_name}) grad mismatch: {(ge, gd, gw, gsc, gsr)}"
        print(f"  [PASS] Test 1 ({cfg_name}): |NLL_wb - NLL_mvn| = {diff:.2e}, max_grad_diff = {max(ge, gd, gw, gsc, gsr):.2e}")

    # ------------------------------------------------------------------
    # Test 2: Closed-form LOO vs Explicit M-loop Leave-One-Out Ridge
    # ------------------------------------------------------------------
    for cfg_name, use_core, use_root, m, d_dim in [
        ("loo_plain", False, False, 19, 4),
        ("loo_core_and_root", True, True, 21, 3),
    ]:
        e = torch.randn(m, dtype=torch.float64)
        W = 0.4 * torch.randn(m, d_dim, dtype=torch.float64)
        d_vec = 0.05 + 0.25 * torch.rand(m, dtype=torch.float64)
        core_id = torch.randint(0, 4, (m,)) if use_core else None
        sc = torch.tensor(0.3, dtype=torch.float64) if use_core else None
        sr = torch.tensor(0.4, dtype=torch.float64) if use_root else None

        res_full = woodbury_gauss_root(e, W, d_vec, core_id=core_id, sigma_core=sc, sigma_root=sr)
        exact_loo = torch.empty(m, dtype=torch.float64)
        exact_vloo = torch.empty(m, dtype=torch.float64)

        # Build exact full covariance Sigma for brute-force conditioning
        Sigma = torch.diag(d_vec) + W @ W.transpose(0, 1)
        if sr is not None:
            Sigma = Sigma + (sr ** 2) * torch.ones((m, m), dtype=torch.float64)
        if core_id is not None and sc is not None:
            Z = F.one_hot(core_id, num_classes=int(core_id.max().item()) + 1).to(dtype=torch.float64)
            Sigma = Sigma + (sc ** 2) * (Z @ Z.transpose(0, 1))

        for c in range(m):
            mask = torch.arange(m) != c
            S_oo = Sigma[mask][:, mask]
            S_co = Sigma[c, mask]
            sol = torch.linalg.solve(S_oo, S_co)
            exact_loo[c] = (sol * e[mask]).sum()
            exact_vloo[c] = Sigma[c, c] - (S_co * sol).sum()

        diff_mu = float((res_full.e_hat_loo - exact_loo).abs().max())
        diff_var = float((res_full.v_loo - exact_vloo).abs().max())
        assert diff_mu < 1e-5, f"Test 2 ({cfg_name}) LOO mean mismatch: {diff_mu}"
        assert diff_var < 1e-5, f"Test 2 ({cfg_name}) LOO var mismatch: {diff_var}"
        print(f"  [PASS] Test 2 ({cfg_name}): max|e_loo - exact| = {diff_mu:.2e}, max|v_loo - exact| = {diff_var:.2e}")

    # ------------------------------------------------------------------
    # Test 3: Blunder Dissociation (-2.0 single child) vs Collective Shift (4 siblings drop)
    # ------------------------------------------------------------------
    m = 12
    W_syn = torch.zeros((m, 2), dtype=torch.float64)
    W_syn[:, 0] = 0.5  # shared factor loading
    W_syn[:, 1] = torch.linspace(-0.2, 0.2, m, dtype=torch.float64)
    s2_syn = torch.full((m,), 0.05 ** 2, dtype=torch.float64)
    tau2_syn = torch.full((m,), 0.02 ** 2, dtype=torch.float64)
    d0_syn = s2_syn + tau2_syn
    lp_syn = torch.full((m,), math.log(0.05 / 0.95), dtype=torch.float64)
    mub_syn = torch.tensor(0.35, dtype=torch.float64)
    sb_syn = torch.tensor(0.45, dtype=torch.float64)

    # Case A: 11 healthy siblings (~0.0) + 1 catastrophic -2.0 blunder at index 0
    e_blunder = torch.zeros(m, dtype=torch.float64)
    e_blunder[0] = -2.0
    res_g_a = woodbury_gauss_root(e_blunder, W_syn, d0_syn)
    res_t_a = woodbury_student_t_root(e_blunder, W_syn, d0_syn, nu=4.0, em_steps=5)
    res_m_a = woodbury_mixture_root(e_blunder, W_syn, s2_syn, tau2_syn, lp_syn, mub_syn, sb_syn, em_steps=5)

    assert abs(float(res_g_a.theta_hat[0])) > 0.25, "Gaussian should be dragged down by -2.0 blunder"
    assert abs(float(res_t_a.theta_hat[0])) < 0.05, f"Student-t failed to dissociate blunder: {res_t_a.theta_hat}"
    assert float(res_t_a.weights[0]) < 0.05, f"Student-t weight on blunder too high: {res_t_a.weights[0]}"
    assert abs(float(res_m_a.theta_hat[0])) < 0.05, f"Mixture failed to dissociate blunder: {res_m_a.theta_hat}"
    assert float(res_m_a.gamma_blunder[0]) > 0.99, f"Mixture gamma on blunder too low: {res_m_a.gamma_blunder[0]}"
    assert float(res_m_a.gamma_blunder[1:].max()) < 0.05, f"Mixture false blunder on healthy kids: {res_m_a.gamma_blunder[1:]}"
    print(
        f"  [PASS] Test 3A (single -2.0 blunder): "
        f"gauss theta0={float(res_g_a.theta_hat[0]):+.3f}, "
        f"student_t theta0={float(res_t_a.theta_hat[0]):+.4f} (u0={float(res_t_a.weights[0]):.4f}), "
        f"mixture theta0={float(res_m_a.theta_hat[0]):+.4f} (gamma0={float(res_m_a.gamma_blunder[0]):.5f})"
    )

    # Case B: Collective drop where 4 observed siblings ALL drop together by -0.4 (true theta0 = -0.8)
    m_b = 4
    W_b = W_syn[:m_b]
    e_coll = torch.full((m_b,), -0.4, dtype=torch.float64)
    res_t_b = woodbury_student_t_root(e_coll, W_b, d0_syn[:m_b], nu=4.0, em_steps=5)
    res_m_b = woodbury_mixture_root(e_coll, W_b, s2_syn[:m_b], tau2_syn[:m_b], lp_syn[:m_b], mub_syn, sb_syn, em_steps=5)
    assert float(res_t_b.theta_hat[0]) < -0.55, f"Student-t failed collective shift: {res_t_b.theta_hat}"
    assert float(res_m_b.theta_hat[0]) < -0.55, f"Mixture failed collective shift: {res_m_b.theta_hat}"
    assert float(res_m_b.gamma_blunder.mean()) < 0.10, f"Mixture misclassified collective drop as blunders: {res_m_b.gamma_blunder}"
    print(
        f"  [PASS] Test 3B (4-sibling collective -0.4 drop): "
        f"student_t theta0={float(res_t_b.theta_hat[0]):+.3f} (mean u={float(res_t_b.weights.mean()):.3f}), "
        f"mixture theta0={float(res_m_b.theta_hat[0]):+.3f} (mean gamma={float(res_m_b.gamma_blunder.mean()):.4f})"
    )

    # Bonus Check: Student-t (nu=1e7) and Mixture (p -> 0) converge to exact Gaussian NLL!
    e_norm = 0.08 * torch.randn(m, dtype=torch.float64)
    cid_syn = torch.randint(0, 3, (m,))
    sc_syn = torch.tensor(0.15, dtype=torch.float64)
    sr_syn = torch.tensor(0.20, dtype=torch.float64)
    res_g_n = woodbury_gauss_root(e_norm, W_syn, d0_syn, core_id=cid_syn, sigma_core=sc_syn, sigma_root=sr_syn)
    res_t_inf = woodbury_student_t_root(e_norm, W_syn, d0_syn, nu=1e7, core_id=cid_syn, sigma_core=sc_syn, sigma_root=sr_syn, em_steps=3)
    res_m_zero = woodbury_mixture_root(
        e_norm, W_syn, s2_syn, tau2_syn, torch.full((m,), -30.0, dtype=torch.float64), mub_syn, sb_syn,
        core_id=cid_syn, sigma_core=sc_syn, sigma_root=sr_syn, em_steps=3,
    )
    assert abs(float(res_t_inf.nll_sum) - float(res_g_n.nll_sum)) < 1e-4
    assert abs(float(res_m_zero.nll_sum) - float(res_g_n.nll_sum)) < 1e-5
    print(
        f"  [PASS] Test 3C (Gaussian limit check w/ Root+Core ETF): "
        f"|NLL_t(inf)-NLL_g|={abs(float(res_t_inf.nll_sum)-float(res_g_n.nll_sum)):.2e}, "
        f"|NLL_mix(p=0)-NLL_g|={abs(float(res_m_zero.nll_sum)-float(res_g_n.nll_sum)):.2e}"
    )

    # Test 3D: Asymmetric Case D1/D2 Guards (#451, #453)
    # Case D1: good main Core C0 (m=6, mild -0.12 curse) + crashed 1-visit Core C1 (m=1, e=-1.71)
    r_d1 = torch.tensor([-0.12, -0.10, -0.14, -0.11, -0.13, -0.12, -1.71], dtype=torch.float64)
    d0_d1 = torch.full((7,), 0.06 ** 2 + 0.179 ** 2 / (15.0 ** 0.534), dtype=torch.float64)
    c_obs_d1 = torch.tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.long)
    f_obs_d1 = torch.tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.long)
    c_ev_d1 = torch.tensor([0, 1], dtype=torch.long)
    f_ev_d1 = torch.tensor([0, 1], dtype=torch.long)
    sh_d1 = _robust_shrunk_hier_core(
        r_d1, d0_d1, c_obs_d1, f_obs_d1, c_ev_d1, f_ev_d1,
        0.150, 0.060, 0.070, "student_t", 3.5, 0.45, 0.55, 0.04, 8,
        core_min_obs=3, asym_guard=True,
    )
    assert float(sh_d1[1]) < float(sh_d1[0]), f"Case D1 guard failed: crashed C1 ({sh_d1[1]:.4f}) vaulted over C0 ({sh_d1[0]:.4f})"

    # Case D2: all obs in 1 Core C0 -> drop shifts unobserved C1 down equally; rise clamps C1 to 0.0
    r_d2_drop = torch.full((6,), -0.40, dtype=torch.float64)
    r_d2_rise = torch.full((6,), +0.40, dtype=torch.float64)
    c_obs_d2 = torch.zeros(6, dtype=torch.long)
    f_obs_d2 = torch.zeros(6, dtype=torch.long)
    sh_d2_drop = _robust_shrunk_hier_core(
        r_d2_drop, d0_d1[:6], c_obs_d2, f_obs_d2, c_ev_d1, f_ev_d1,
        0.150, 0.060, 0.070, "student_t", 3.5, 0.45, 0.55, 0.04, 8,
        core_min_obs=3, asym_guard=True,
    )
    sh_d2_rise = _robust_shrunk_hier_core(
        r_d2_rise, d0_d1[:6], c_obs_d2, f_obs_d2, c_ev_d1, f_ev_d1,
        0.150, 0.060, 0.070, "student_t", 3.5, 0.45, 0.55, 0.04, 8,
        core_min_obs=3, asym_guard=True,
    )
    assert abs(float(sh_d2_drop[0]) - float(sh_d2_drop[1])) < 1e-6 and float(sh_d2_drop[1]) < -0.25
    assert float(sh_d2_rise[0]) > 0.25 and abs(float(sh_d2_rise[1])) < 1e-6
    print(
        f"  [PASS] Test 3D (Asymmetric D1/D2 guards): D1 C0={float(sh_d1[0]):+.3f} > C1_crash={float(sh_d1[1]):+.3f}; "
        f"D2 drop=({float(sh_d2_drop[0]):+.3f},{float(sh_d2_drop[1]):+.3f}), rise=({float(sh_d2_rise[0]):+.3f},{float(sh_d2_rise[1]):+.3f})"
    )

    # Test 3E: tau2(1)==inf, sb >= sb_min floor, and eval drift consistency (beta(n) != 0)
    dn_chk = DriftNoiseConfig(beta0=0.20, beta1=0.04, sigma_obs=0.179, tau_gamma=0.534)
    t2_chk = dn_chk.tau2_torch(torch.tensor([1.0, 2.0, 16.0]))
    assert torch.isinf(t2_chk[0]) and torch.isfinite(t2_chk[1]) and abs(float(t2_chk[1]) - 0.179 ** 2) < 1e-6
    fh_sb = FactorHead(in_ch=8, dim=2, arch="pooled_mlp", pooled_input=True, tail="mixture", sb_min=0.45, init_sb=0.55)
    with torch.no_grad():
        fh_sb.raw_sb.fill_(-100.0)
    assert float(fh_sb.sb.detach()) >= 0.45 - 1e-6, f"sb floor violated: {float(fh_sb.sb.detach())}"

    # Synthetic zero-residual dataset with pure visit drift Q = inv(g(v0) + beta(n))
    tf_chk = ValueTransform("logit", clip_eps=0.01)
    n_syn = 24
    v0_syn = np.linspace(0.3, 0.7, n_syn, dtype=np.float32)
    vis_syn = np.linspace(16.0, 256.0, n_syn, dtype=np.float32)
    bt_syn = dn_chk.beta_torch(torch.from_numpy(vis_syn)).numpy()
    q_syn = tf_chk.inv_np(tf_chk.fwd_np(v0_syn) + bt_syn)
    ds_syn = FactorDataset(
        feats=torch.zeros((n_syn, 8), dtype=torch.float32),
        e_base=np.zeros(n_syn, dtype=np.float32),
        z_e=np.zeros(n_syn, dtype=np.float32),
        v0=v0_syn, q=q_syn, visits=vis_syn,
        core_id=np.arange(n_syn, dtype=np.int32) % 3,
        f_id=np.arange(n_syn, dtype=np.int32) % 2,
        root_off=np.array([0, n_syn], dtype=np.int64),
        root_q=np.array([0.5], dtype=np.float32),
        feat_mode="t2_y", pooled=True,
    )
    fh_zero = FactorHead(in_ch=8, dim=2, arch="pooled_mlp", pooled_input=True, tail="student_t", core_etf=True, root_etf=True)
    with torch.no_grad():
        for p in fh_zero.mlp.parameters():
            p.zero_()
    ev_drift = evaluate_factor_model(
        fh_zero, ds_syn, tf_chk, dn_chk, torch.device("cpu"),
        eval_min_visits=16.0, random_ks=(8,), puct_ks=(), verbose=False,
    )
    for m_chk in ("root_mean", "core_mean", "factor_head"):
        mse_chk = ev_drift["random_k"]["8"][m_chk]["mse"]
        assert mse_chk < 1e-10, f"Eval drift consistency failed for {m_chk}: MSE={mse_chk}"
    print(f"  [PASS] Test 3E (tau2(1)=inf, sb_min=0.45 floor, eval drift consistency MSE < 1e-10)")

    # Test 3F: --mix-left-only positive-gem immunity + negative-blunder dissociation (#483/#484/#485)
    e_pos_gem = torch.zeros(m, dtype=torch.float64)
    e_pos_gem[0] = +1.5  # +7+ sigma positive winning tactical gem (like D3 loc[55])
    res_m_std_pos = woodbury_mixture_root(e_pos_gem, W_syn, s2_syn, tau2_syn, lp_syn, mub_syn, sb_syn, em_steps=8, left_only=False)
    res_m_lo_pos = woodbury_mixture_root(e_pos_gem, W_syn, s2_syn, tau2_syn, lp_syn, mub_syn, sb_syn, em_steps=8, left_only=True)
    res_m_lo_neg = woodbury_mixture_root(e_blunder, W_syn, s2_syn, tau2_syn, lp_syn, mub_syn, sb_syn, em_steps=8, left_only=True)
    assert float(res_m_std_pos.gamma_blunder[0]) > 0.5, "Sanity: standard 2-comp mix flags wide positive gem"
    assert float(res_m_lo_pos.gamma_blunder[0]) == 0.0, f"mix-left-only flagged positive gem: {float(res_m_lo_pos.gamma_blunder[0])}"
    assert float(res_m_lo_pos.theta_hat[0]) > 0.0, f"mix-left-only flipped sign on positive gem: {float(res_m_lo_pos.theta_hat[0])}"
    assert float(res_m_lo_neg.gamma_blunder[0]) > 0.99, f"mix-left-only failed to flag -2.0 blunder: {float(res_m_lo_neg.gamma_blunder[0])}"
    assert abs(float(res_m_lo_neg.theta_hat[0])) < 0.05, f"mix-left-only failed to dissociate -2.0 blunder: {float(res_m_lo_neg.theta_hat[0])}"
    print(
        f"  [PASS] Test 3F (mix-left-only): pos +1.5 gem gamma={float(res_m_lo_pos.gamma_blunder[0]):.1f} (vs std {float(res_m_std_pos.gamma_blunder[0]):.3f}), "
        f"neg -2.0 blunder gamma={float(res_m_lo_neg.gamma_blunder[0]):.5f}, theta0={float(res_m_lo_neg.theta_hat[0]):+.4f}"
    )

    # Test 3G: --scalar-b, --b-reg, --w-reg, paired-bootstrap CI, & backward-compat checkpoint schema
    fh_sb_only = FactorHead(
        in_ch=8, dim=4, arch="pooled_mlp", pooled_input=True, tail="student_t",
        s_min=0.045, init_s=0.060, scalar_b=True, core_etf=True, root_etf=True,
    )
    x_rand = torch.randn(16, 8)
    b_out, w_out, s_out, _ = fh_sb_only(x_rand)
    assert float(b_out.std().detach()) == 0.0, "scalar_b must emit identical b_0 for all kids"
    assert float(s_out.min().detach()) >= 0.045 - 1e-6, f"s_min=0.045 violated: {float(s_out.min().detach())}"
    # Verify scalar_b=False preserves exact legacy state_dict keys (no global_b)
    fh_legacy = FactorHead(in_ch=8, dim=4, arch="pooled_mlp", pooled_input=True, tail="student_t", scalar_b=False)
    assert "global_b" not in fh_legacy.state_dict()
    assert "global_b" in fh_sb_only.state_dict()
    ci_chk = _paired_bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 3.0, 4.0, 5.0]), n_boot=500, seed=0)
    assert abs(ci_chk["mean"] - (-1.0)) < 1e-9 and abs(ci_chk["lo95"] - (-1.0)) < 1e-9 and abs(ci_chk["hi95"] - (-1.0)) < 1e-9
    print("  [PASS] Test 3G (scalar_b, s_min=0.045, legacy state_dict compat, paired-bootstrap CI)")

    # ------------------------------------------------------------------
    # Test 4: 1-Epoch CPU Smoke Run on 20 Real gen1468/t1e Roots
    # ------------------------------------------------------------------
    if model_dir is None or smoke_data is None:
        print("  [SKIP] Test 4: pass --model-dir and --smoke-data to run 20-root real gen1468/t1e smoke test.")
        return

    dev = torch.device("cpu")
    t0 = time.time()
    trunk, t2, meta = load_frozen_backbone(model_dir, dev)
    lview_v2 = bool(meta.get("lview_v2", True))
    raw = load_raw_roots(
        [smoke_data],
        max_roots=20,
        min_total_visits=200.0,
        min_ver_kids=8,
        ver_threshold=4.0,
        max_kids_per_root=96,
        core_mode="fc",
        seed=0,
    )
    assert len(raw.root_q) == 20, f"Expected 20 roots, got {len(raw.root_q)}"

    # Verify pos_pair child-board reconstruction against live RootValue static value sv (v0)
    with torch.no_grad():
        c_act = torch.from_numpy(np.ascontiguousarray(raw.child_act[:128]).view(np.int16))
        c_cnt = torch.from_numpy(np.ascontiguousarray(raw.child_cnt[:128]))
        L._mask_inactive_(c_act, c_cnt)
        planes = L.sparse_planes_masked(c_act)
        scal = torch.from_numpy(np.ascontiguousarray(raw.child_scal[:128], dtype=np.float32))
        cx = reconstruct_child_pos_dense(planes, scal, lview_v2=lview_v2)
        v1net = L.RootValue(trunk, t2, bool(meta.get("t1_node", True)))
        v_rec = 1.0 - torch.sigmoid(v1net(cx)).numpy()
        corr_v0 = float(np.corrcoef(v_rec, raw.v0[:128])[0, 1])
        assert corr_v0 > 0.97, f"Child board reconstruction corr with sv too low: {corr_v0:.4f}"
        print(f"  [PASS] Test 4A (pos_pair child-board reconstruction): corr(1 - RootValue(s_c), sv) = {corr_v0:.4f}")

    ds = extract_features_dataset(raw, trunk, t2, dev, feat_mode="t2_y", pool_only=False, batch_kids=512, lview_v2=lview_v2, keep_raw=True)
    tf = ValueTransform("logit", clip_eps=0.01)
    sc_def = tf.default_scales()
    dn = DriftNoiseConfig(sigma_obs=sc_def["sigma_obs"], tau_gamma=0.5)

    for tail_name in ("gauss", "student_t", "mixture"):
        head = FactorHead(
            in_ch=ds.in_ch,
            dim=4,
            arch="conv3x3_pool",
            hidden=32,
            norm="bn",
            tail=tail_name,
            init_s=sc_def["init_s"],
            s_min=sc_def["s_min"],
            s_max=sc_def["s_max"],
            init_mu_b=sc_def["mu_b"],
            init_sb=sc_def["sb"],
            core_etf=True,
            root_etf=True,
            init_sigma_core=sc_def["sigma_core"],
            init_sigma_root=sc_def["sigma_root"],
            anchor_energy=(tail_name == "mixture"),
            energy_lam=sc_def["energy_lam"],
            learn_energy_lam=(tail_name == "mixture"),
        )
        hist = train_factor_model(
            head, ds, tf, dn, dev,
            epochs=1, batch_roots=5, lr=2e-3, loo_weight=0.2,
            nu=4.0, em_steps=3, min_train_visits=4.0, max_train_kids=64,
            val_ds=ds, verbose=False,
        )
        assert math.isfinite(hist["train_nll"][0]), f"Non-finite train NLL for {tail_name}"
        assert math.isfinite(hist["val_nll"][0]), f"Non-finite val NLL for {tail_name}"
        print(f"  [PASS] Test 4B (1-ep CPU smoke, tail={tail_name:<9}): train_nll={hist['train_nll'][0]:.4f}, val_nll={hist['val_nll'][0]:.4f}")

    # Quick smoke of pooled_mlp architecture on spatial features
    mlp_head = FactorHead(
        in_ch=ds.in_ch, dim=4, arch="pooled_mlp", hidden=32, tail="student_t",
        init_s=sc_def["init_s"], core_etf=True, root_etf=True,
    )
    h_mlp = train_factor_model(
        mlp_head, ds, tf, dn, dev, epochs=1, batch_roots=5, lr=2e-3,
        loo_weight=0.1, min_train_visits=4.0, max_train_kids=64, val_ds=ds, verbose=False,
    )
    assert math.isfinite(h_mlp["val_nll"][0])
    print(f"  [PASS] Test 4B2 (1-ep CPU smoke, arch=pooled_mlp): train_nll={h_mlp['train_nll'][0]:.4f}, val_nll={h_mlp['val_nll'][0]:.4f}")

    # Full eval + dump-cases smoke on the trained mixture model
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmpf:
        tmp_json = tmpf.name
    try:
        res_ev = evaluate_factor_model(
            head, ds, tf, dn, dev,
            eval_min_visits=8.0,
            random_ks=(3, 8),
            puct_ks=(5, 10),
            dump_cases_path=tmp_json,
            dump_cases_n=6,
            verbose=True,
        )
        dumped = json.load(open(tmp_json))
        assert len(dumped["cases"]) > 0, "dump-cases exported 0 cases"
        c0 = dumped["cases"][0]
        assert "root_active" in c0 and "trajectories" in c0 and "source" in c0 and len(c0["children"]) > 0
        print(f"  [PASS] Test 4C (eval + dump-cases): {len(dumped['cases'])} cases exported cleanly (src={c0['source']}, {time.time() - t0:.1f}s total)")
    finally:
        if os.path.exists(tmp_json):
            os.remove(tmp_json)

    print("ALL FACTOR LAB UNIT TESTS PASSED!", flush=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint (`extract`, `train`, `eval`, `--run-tests`)
# ---------------------------------------------------------------------------

def _add_common_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--transform", choices=["v", "logit", "probit"], default="logit")
    p.add_argument("--clip-eps", type=float, default=0.01)
    p.add_argument("--tail", choices=["gauss", "student_t", "mixture"], default="student_t")
    p.add_argument("--nu", type=float, default=3.5, help="Student-t degrees of freedom (calibrated #445 default 3.5)")
    p.add_argument("--em-steps", type=int, default=8, help="Max EM/IRLS inner steps with 1e-5 early-exit convergence")
    p.add_argument("--dim", type=int, default=4, help="Latent factor dimension d")
    p.add_argument("--arch", choices=["conv3x3_pool", "pooled_mlp"], default="conv3x3_pool")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--norm", choices=["bn", "gn"], default="bn")
    p.add_argument("--core-etf", action="store_true", help="Include 0-param discrete Core (FC) factor eta_{s,core}")
    p.add_argument("--root-etf", action="store_true", help="Include 0-param discrete Root factor eta_{s,root}")
    p.add_argument("--anchor-energy", action="store_true", help="Anchor prior mean on + lam * z_C(E_c)")
    p.add_argument("--energy-lam", type=float, default=None, help="Energy anchor weight in transformed space")
    p.add_argument("--fix-energy-lam", action="store_true", help="Keep --energy-lam fixed instead of learning it")
    p.add_argument("--mixture-global-p", action="store_true", help="Use global blunder prob p instead of per-child head")
    p.add_argument("--init-p", type=float, default=0.04)
    p.add_argument("--init-s", type=float, default=None)
    p.add_argument("--s-min", type=float, default=None)
    p.add_argument("--s-max", type=float, default=None)
    p.add_argument("--mix-mu-b", type=float, default=None)
    p.add_argument("--mix-sb", type=float, default=None)
    p.add_argument("--mix-sb-min", type=float, default=None, help="Minimum floor on mixture S_b (default 0.45 in logit)")
    p.add_argument("--mix-left-only", action="store_true", help="One-sided mixture gate: gamma=0 for r>=0, pure variance inflation (zero +mu_b addback)")
    p.add_argument("--fix-blunder-params", action="store_true")
    p.add_argument("--scalar-b", action="store_true", help="Replace per-child static bias b_c with a single learnable global scalar b_0")
    p.add_argument("--sigma-core", type=float, default=None)
    p.add_argument("--sigma-root", type=float, default=None)
    p.add_argument("--fix-etf-scales", action="store_true")
    p.add_argument("--drift-beta", type=str, default="0.0", help="Visit drift beta0[,beta1,beta2,gamma_b]")
    p.add_argument("--drift-table", type=str, default=None, help="Optional JSON [[n, beta], ...] visit drift table")
    p.add_argument("--sigma-obs", type=float, default=None, help="Obs noise sigma_obs (calibrated #445 default 0.179 logit)")
    p.add_argument("--tau-gamma", "--gamma", dest="tau_gamma", type=float, default=0.534, help="Noise decay exponent (calibrated #445 default 0.534)")
    p.add_argument("--prior-scale", type=float, default=1.0, help="Prior precision multiplier alpha on theta_s")
    p.add_argument("--core-min-obs", type=int, default=3, help="Asymmetric Case D1 core_min threshold on positive eta_core")
    p.add_argument("--no-asym-guard", action="store_true", help="Disable Case D1/D2 asymmetric guards during eval")


def _build_transform_and_dn(args: argparse.Namespace) -> Tuple[ValueTransform, DriftNoiseConfig, Dict[str, float]]:
    tf = ValueTransform(args.transform, clip_eps=args.clip_eps)
    defs = tf.default_scales()
    b0, b1, b2, gb = DriftNoiseConfig.parse_drift_spec(args.drift_beta)
    dtab = None
    if args.drift_table:
        raw_t = json.load(open(args.drift_table))
        dtab = sorted([(float(k), float(v)) for k, v in raw_t])
    dn = DriftNoiseConfig(
        beta0=b0,
        beta1=b1,
        beta2=b2,
        gamma_b=gb,
        sigma_obs=defs["sigma_obs"] if args.sigma_obs is None else args.sigma_obs,
        tau_gamma=args.tau_gamma,
        drift_table=dtab,
    )
    return tf, dn, defs


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Shared Hidden State / Latent-Factor Sibling Model Lab")
    ap.add_argument("--run-tests", action="store_true", help="Run mandatory CPU unit test suite and exit")
    ap.add_argument("--model-dir", type=str, default=None, help="Frozen gen checkpoint dir (for --run-tests or live mode)")
    ap.add_argument("--smoke-data", type=str, default=None, help="Data dir (e.g. gen1468) for Test 4 smoke run")

    sub = ap.add_subparsers(dest="cmd")

    # --- extract ---
    p_ext = sub.add_parser("extract", help="Pre-extract and cache frozen PosNet/T2Net features + ehead scores")
    p_ext.add_argument("--model-dir", required=True, type=str)
    p_ext.add_argument("--data", required=True, nargs="+", type=str)
    p_ext.add_argument("--out", required=True, type=str)
    p_ext.add_argument("--feat-mode", choices=["t2_y", "pos_pair"], default="t2_y")
    p_ext.add_argument("--pool-only", action="store_true", help="Cache pooled features only (smaller & faster for MLP)")
    p_ext.add_argument("--core-mode", choices=["fc", "f", "fm"], default="fc")
    p_ext.add_argument("--max-roots", type=int, default=None)
    p_ext.add_argument("--max-roots-per-gen", type=int, default=None)
    p_ext.add_argument("--min-total-visits", type=float, default=200.0)
    p_ext.add_argument("--min-ver-kids", type=int, default=4)
    p_ext.add_argument("--min-kid-visits", type=float, default=1.0)
    p_ext.add_argument("--max-kids-per-root", type=int, default=None)
    p_ext.add_argument("--batch-kids", type=int, default=2048)
    p_ext.add_argument("--keep-raw", action="store_true", help="Store raw active/scalars in cache for --dump-cases")
    p_ext.add_argument("--device", type=str, default="auto")
    p_ext.add_argument("--seed", type=int, default=0)

    # --- train ---
    p_tr = sub.add_parser("train", help="Train FactorHead and run strict out-of-sample evaluation")
    p_tr.add_argument("--train-cache", type=str, default=None)
    p_tr.add_argument("--val-cache", type=str, default=None)
    p_tr.add_argument("--model-dir", type=str, default=None, help="Required if extracting directly from --train-data/--val-data")
    p_tr.add_argument("--train-data", nargs="+", type=str, default=None)
    p_tr.add_argument("--val-data", nargs="+", type=str, default=None)
    p_tr.add_argument("--feat-mode", choices=["t2_y", "pos_pair"], default="t2_y")
    p_tr.add_argument("--pool-only", action="store_true")
    p_tr.add_argument("--core-mode", choices=["fc", "f", "fm"], default="fc")
    p_tr.add_argument("--max-train-roots", type=int, default=None)
    p_tr.add_argument("--max-val-roots", type=int, default=None)
    _add_common_model_args(p_tr)
    p_tr.add_argument("--epochs", type=int, default=10)
    p_tr.add_argument("--batch-roots", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=2e-3)
    p_tr.add_argument("--wd", type=float, default=1e-4)
    p_tr.add_argument("--w-reg", type=float, default=0.0, help="Explicit L2 penalty on w_c (w_reg * mean(w_c^2))")
    p_tr.add_argument("--b-reg", type=float, default=0.0, help="L2 penalty on centered per-child bias (b_c - mean(b_c))^2")
    p_tr.add_argument("--loo-weight", type=float, default=0.0)
    p_tr.add_argument("--min-train-visits", type=float, default=4.0)
    p_tr.add_argument("--max-train-kids", type=int, default=128)
    p_tr.add_argument("--eval-min-visits", type=float, default=16.0)
    p_tr.add_argument("--puct-order", choices=["v0", "energy"], default="energy")
    p_tr.add_argument("--energy-v-lam", "--energy-w", dest="energy_v_lam", type=float, default=0.035, help="Post-hoc z_C(E) weight for +energy eval baselines")
    p_tr.add_argument("--puct-energy-w", type=float, default=0.035, help="z_C(E) weight used strictly for PUCT arrival ordering")
    p_tr.add_argument("--eval-zero-b", action="store_true", help="Zero static b_c during evaluation")
    p_tr.add_argument("--save-ckpt", type=str, default=None)
    p_tr.add_argument("--dump-cases", type=str, default=None)
    p_tr.add_argument("--dump-cases-n", type=int, default=24)
    p_tr.add_argument("--dump-sources", type=str, default=None, help="Comma-separated chunk#grp substrings to pin in --dump-cases")
    p_tr.add_argument("--device", type=str, default="auto")
    p_tr.add_argument("--seed", type=int, default=0)

    # --- eval ---
    p_ev = sub.add_parser("eval", help="Evaluate a saved FactorHead checkpoint on a held-out cache or data dir")
    p_ev.add_argument("--ckpt", required=True, type=str)
    p_ev.add_argument("--val-cache", type=str, default=None)
    p_ev.add_argument("--model-dir", type=str, default=None)
    p_ev.add_argument("--val-data", nargs="+", type=str, default=None)
    p_ev.add_argument("--max-val-roots", type=int, default=None)
    p_ev.add_argument("--eval-min-visits", type=float, default=16.0)
    p_ev.add_argument("--puct-order", choices=["v0", "energy"], default="energy")
    p_ev.add_argument("--energy-v-lam", "--energy-w", dest="energy_v_lam", type=float, default=0.035, help="Post-hoc z_C(E) weight for +energy eval baselines")
    p_ev.add_argument("--puct-energy-w", type=float, default=0.035, help="z_C(E) weight used strictly for PUCT arrival ordering")
    p_ev.add_argument("--prior-scale", type=float, default=None)
    p_ev.add_argument("--em-steps", type=int, default=None)
    p_ev.add_argument("--core-min-obs", type=int, default=3)
    p_ev.add_argument("--no-asym-guard", action="store_true")
    p_ev.add_argument("--mix-left-only", action="store_true", help="Override mixture inference to one-sided zero-addback gate")
    p_ev.add_argument("--eval-zero-b", action="store_true", help="Zero static b_c during evaluation (w_c-only ablation)")
    p_ev.add_argument("--dump-cases", type=str, default=None)
    p_ev.add_argument("--dump-cases-n", type=int, default=24)
    p_ev.add_argument("--dump-sources", type=str, default=None, help="Comma-separated chunk#grp substrings to pin in --dump-cases")
    p_ev.add_argument("--device", type=str, default="auto")
    p_ev.add_argument("--seed", type=int, default=777)

    args = ap.parse_args(argv)

    if args.run_tests:
        run_unit_tests(model_dir=args.model_dir, smoke_data=args.smoke_data)
        return

    if not args.cmd:
        ap.print_help()
        return

    dev_str = args.device
    if dev_str == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(dev_str)

    if args.cmd == "extract":
        t0 = time.time()
        trunk, t2, meta = load_frozen_backbone(args.model_dir, dev)
        lview_v2 = bool(meta.get("lview_v2", True))
        raw = load_raw_roots(
            args.data,
            max_roots=args.max_roots,
            max_roots_per_gen=args.max_roots_per_gen,
            min_total_visits=args.min_total_visits,
            min_ver_kids=args.min_ver_kids,
            min_kid_visits=1.0,
            max_kids_per_root=None,
            core_mode=args.core_mode,
            seed=args.seed,
        )
        ds = extract_features_dataset(
            raw, trunk, t2, dev,
            feat_mode=args.feat_mode,
            pool_only=args.pool_only,
            batch_kids=args.batch_kids,
            lview_v2=lview_v2,
            keep_raw=args.keep_raw,
            save_min_visits=args.min_kid_visits,
            save_max_kids=args.max_kids_per_root,
            seed=args.seed,
        )
        ds.save(args.out, include_raw=args.keep_raw)
        gb = ds.feats.numel() * ds.feats.element_size() / (1024 ** 3)
        print(
            f"Saved cache {args.out}: roots={ds.num_roots}, kids={ds.num_kids}, "
            f"feats={tuple(ds.feats.shape)} ({gb:.2f} GB) in {time.time() - t0:.1f}s",
            flush=True,
        )
        return

    if args.cmd == "train":
        tf, dn, defs = _build_transform_and_dn(args)
        trunk = t2 = None
        lview_v2 = True

        if args.train_cache:
            train_ds = FactorDataset.load(args.train_cache)
        else:
            assert args.model_dir and args.train_data, "Provide --train-cache OR (--model-dir + --train-data)"
            trunk, t2, meta = load_frozen_backbone(args.model_dir, dev)
            lview_v2 = bool(meta.get("lview_v2", True))
            raw_tr = load_raw_roots(
                args.train_data,
                max_roots=args.max_train_roots,
                min_ver_kids=4,
                min_kid_visits=1.0,
                max_kids_per_root=None,
                core_mode=args.core_mode,
                seed=args.seed,
            )
            train_ds = extract_features_dataset(
                raw_tr, trunk, t2, dev, feat_mode=args.feat_mode, pool_only=args.pool_only,
                lview_v2=lview_v2, save_min_visits=args.min_train_visits,
                save_max_kids=args.max_train_kids, seed=args.seed,
            )

        if args.val_cache:
            val_ds = FactorDataset.load(args.val_cache)
        elif args.val_data:
            if trunk is None:
                assert args.model_dir, "Provide --model-dir to extract --val-data"
                trunk, t2, meta = load_frozen_backbone(args.model_dir, dev)
                lview_v2 = bool(meta.get("lview_v2", True))
            raw_va = load_raw_roots(
                args.val_data,
                max_roots=args.max_val_roots,
                min_ver_kids=4,
                min_kid_visits=1.0,
                core_mode=args.core_mode,
                seed=args.seed + 1,
            )
            val_ds = extract_features_dataset(
                raw_va, trunk, t2, dev, feat_mode=args.feat_mode, pool_only=args.pool_only,
                lview_v2=lview_v2, keep_raw=bool(args.dump_cases),
            )
        else:
            val_ds = None

        model = FactorHead(
            in_ch=train_ds.in_ch,
            dim=args.dim,
            arch=("pooled_mlp" if train_ds.pooled else args.arch),
            hidden=args.hidden,
            norm=args.norm,
            tail=args.tail,
            global_p=args.mixture_global_p,
            feat_mode=train_ds.feat_mode,
            pooled_input=train_ds.pooled,
            init_s=defs["init_s"] if args.init_s is None else args.init_s,
            s_min=defs["s_min"] if args.s_min is None else args.s_min,
            s_max=defs["s_max"] if args.s_max is None else args.s_max,
            init_p=args.init_p,
            init_mu_b=defs["mu_b"] if args.mix_mu_b is None else args.mix_mu_b,
            init_sb=defs["sb"] if args.mix_sb is None else args.mix_sb,
            sb_min=defs["sb_min"] if args.mix_sb_min is None else args.mix_sb_min,
            learn_blunder_params=not args.fix_blunder_params,
            core_etf=args.core_etf,
            root_etf=args.root_etf,
            init_sigma_core=defs["sigma_core"] if args.sigma_core is None else args.sigma_core,
            init_sigma_root=defs["sigma_root"] if args.sigma_root is None else args.sigma_root,
            learn_etf_scales=not args.fix_etf_scales,
            anchor_energy=args.anchor_energy,
            energy_lam=defs["energy_lam"] if args.energy_lam is None else args.energy_lam,
            learn_energy_lam=(args.anchor_energy and not args.fix_energy_lam),
            scalar_b=args.scalar_b,
            n_board=SL.N,
        )

        print(
            f"Training FactorHead ({model.arch}, d={model.dim}, tail={model.tail}, tf={tf.kind}, "
            f"core_etf={model.core_etf}, root_etf={model.root_etf}, anchor_e={model.anchor_energy}, "
            f"scalar_b={model.scalar_b}, mix_left={args.mix_left_only}, s_min={math.exp(model.ln_s_min):.3f}, "
            f"w_reg={args.w_reg}, b_reg={args.b_reg}, params={sum(p.numel() for p in model.parameters()):,}) on {dev}",
            flush=True,
        )
        train_factor_model(
            model, train_ds, tf, dn, dev,
            epochs=args.epochs,
            batch_roots=args.batch_roots,
            lr=args.lr,
            wd=args.wd,
            w_reg=args.w_reg,
            b_reg=args.b_reg,
            loo_weight=args.loo_weight,
            nu=args.nu,
            em_steps=args.em_steps,
            prior_scale=args.prior_scale,
            mix_left_only=args.mix_left_only,
            min_train_visits=args.min_train_visits,
            max_train_kids=args.max_train_kids,
            val_ds=val_ds,
            seed=args.seed,
            verbose=True,
        )

        if args.save_ckpt:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_ckpt)), exist_ok=True)
            ckpt_meta = {
                "in_ch": train_ds.in_ch,
                "feat_mode": train_ds.feat_mode,
                "pooled": train_ds.pooled,
                "core_mode": train_ds.core_mode,
                "n_board": SL.N,
            }
            torch.save({"state_dict": model.state_dict(), "args": vars(args), "meta": ckpt_meta}, args.save_ckpt)
            print(f"Saved checkpoint to {args.save_ckpt}", flush=True)

        if val_ds is not None:
            evaluate_factor_model(
                model, val_ds, tf, dn, dev,
                nu=args.nu,
                em_steps=args.em_steps,
                prior_scale=args.prior_scale,
                eval_min_visits=args.eval_min_visits,
                puct_order=args.puct_order,
                energy_v_lam=args.energy_v_lam,
                puct_energy_w=args.puct_energy_w,
                core_min_obs=args.core_min_obs,
                asym_guard=not args.no_asym_guard,
                mix_left_only=args.mix_left_only,
                eval_zero_b=args.eval_zero_b,
                seed=args.seed + 777,
                dump_cases_path=args.dump_cases,
                dump_cases_n=args.dump_cases_n,
                dump_sources=args.dump_sources.split(",") if args.dump_sources else None,
                verbose=True,
            )
        return

    if args.cmd == "eval":
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        tr_args = argparse.Namespace(**ck["args"])
        ck_meta = ck.get("meta", {})
        tf, dn, defs = _build_transform_and_dn(tr_args)

        if args.val_cache:
            val_ds = FactorDataset.load(args.val_cache)
        else:
            assert args.model_dir and args.val_data, "Provide --val-cache OR (--model-dir + --val-data)"
            trunk, t2, meta = load_frozen_backbone(args.model_dir, dev)
            raw_va = load_raw_roots(
                args.val_data,
                max_roots=args.max_val_roots,
                min_ver_kids=4,
                min_kid_visits=1.0,
                core_mode=ck_meta.get("core_mode", getattr(tr_args, "core_mode", "fc")),
                seed=args.seed,
            )
            val_ds = extract_features_dataset(
                raw_va, trunk, t2, dev,
                feat_mode=ck_meta.get("feat_mode", getattr(tr_args, "feat_mode", "t2_y")),
                pool_only=bool(ck_meta.get("pooled", getattr(tr_args, "pool_only", False))),
                lview_v2=bool(meta.get("lview_v2", True)),
                keep_raw=bool(args.dump_cases),
            )

        model = FactorHead(
            in_ch=int(ck_meta.get("in_ch", val_ds.in_ch)),
            dim=int(tr_args.dim),
            arch=("pooled_mlp" if val_ds.pooled else tr_args.arch),
            hidden=int(tr_args.hidden),
            norm=tr_args.norm,
            tail=tr_args.tail,
            global_p=bool(tr_args.mixture_global_p),
            feat_mode=val_ds.feat_mode,
            pooled_input=val_ds.pooled,
            init_s=defs["init_s"] if getattr(tr_args, "init_s", None) is None else tr_args.init_s,
            s_min=defs["s_min"] if getattr(tr_args, "s_min", None) is None else tr_args.s_min,
            s_max=defs["s_max"] if getattr(tr_args, "s_max", None) is None else tr_args.s_max,
            init_p=float(getattr(tr_args, "init_p", 0.04)),
            init_mu_b=defs["mu_b"] if getattr(tr_args, "mix_mu_b", None) is None else tr_args.mix_mu_b,
            init_sb=defs["sb"] if getattr(tr_args, "mix_sb", None) is None else tr_args.mix_sb,
            sb_min=defs["sb_min"] if getattr(tr_args, "mix_sb_min", None) is None else tr_args.mix_sb_min,
            core_etf=bool(getattr(tr_args, "core_etf", False)),
            root_etf=bool(getattr(tr_args, "root_etf", False)),
            anchor_energy=bool(getattr(tr_args, "anchor_energy", False)),
            scalar_b=bool(getattr(tr_args, "scalar_b", False)),
            n_board=int(ck_meta.get("n_board", SL.N)),
        ).to(dev)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        use_mix_left = bool(args.mix_left_only or getattr(tr_args, "mix_left_only", False))
        val_nll = compute_dataset_nll(
            model, val_ds, tf, dn, dev,
            nu=float(tr_args.nu),
            em_steps=int(tr_args.em_steps if args.em_steps is None else args.em_steps),
            prior_scale=float(tr_args.prior_scale if args.prior_scale is None else args.prior_scale),
            mix_left_only=use_mix_left,
            min_visits=float(getattr(tr_args, "min_train_visits", 4.0)),
            max_kids=int(getattr(tr_args, "max_train_kids", 128)),
        )
        print(f"Eval ckpt={args.ckpt} | val_nll={val_nll:.4f} | scalar_b={model.scalar_b} | mix_left_only={use_mix_left} | energy_w={args.energy_v_lam:.3f}", flush=True)
        evaluate_factor_model(
            model, val_ds, tf, dn, dev,
            nu=float(tr_args.nu),
            em_steps=int(tr_args.em_steps if args.em_steps is None else args.em_steps),
            prior_scale=float(tr_args.prior_scale if args.prior_scale is None else args.prior_scale),
            eval_min_visits=args.eval_min_visits,
            puct_order=args.puct_order,
            energy_v_lam=args.energy_v_lam,
            puct_energy_w=args.puct_energy_w,
            core_min_obs=args.core_min_obs,
            asym_guard=not args.no_asym_guard,
            mix_left_only=use_mix_left,
            eval_zero_b=args.eval_zero_b,
            seed=args.seed,
            dump_cases_path=args.dump_cases,
            dump_cases_n=args.dump_cases_n,
            dump_sources=args.dump_sources.split(",") if args.dump_sources else None,
            verbose=True,
        )


if __name__ == "__main__":
    main()
