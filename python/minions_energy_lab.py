#!/usr/bin/env python3
"""Offline Energy Head Lab (CPU-only, fast vectorized):
- Compares ehead architectures (same 1-scalar ONNX output, 0 Rust/ONNX API change)
- Compares training losses/targets (Boltzmann all vs verified-only n>=2 vs ver+neg vs
  pairwise margin vs calibrated turn-delta value BCE vs hybrid val+boltz vs v0-boosted fusion)
- Evaluates strictly out-of-fold (5-fold group-disjoint CV) + cross-gen (800v -> 1600v)
- Measures standalone ranking, partial correlation pr(Q|v0), v0+lambda*z(E) rescue,
  n=1 calibrated leaf value fusion MAE/RMSE (BOTH raw and de-biased / mean-matched to prevent
  constant-shift artifacts!), and fv=2 softmax calibration.
"""
import argparse, json, math, os, sys, time
import multiprocessing as mp
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(8)


# ---------------------------------------------------------------------------
# Candidate ehead architectures (all take y: [B, C=96, 7, 7] -> [B])
# ---------------------------------------------------------------------------

class Orig4ChReLU(nn.Module):
    """Current T2Net.ehead: Conv 96->4 + BN + ReLU + FC 196->64->1 (13.1k params)."""
    def __init__(self, ch=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, 4, 1, bias=False),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(4 * 49, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, y):
        return self.net(y).squeeze(1)


class Spatial8ChSiLU(nn.Module):
    """2x spatial bottleneck + SiLU (fixes dead ReLUs; 26.0k params)."""
    def __init__(self, ch=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(8 * 49, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, y):
        return self.net(y).squeeze(1)


class GapGmp16ChSiLU(nn.Module):
    """Pure global avg + max pooling over 16 projected channels (3.7k params)."""
    def __init__(self, ch=96):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(ch, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU())
        self.mlp = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, y):
        z = self.proj(y)
        return self.mlp(torch.cat([z.mean(dim=(2, 3)), z.amax(dim=(2, 3))], dim=1)).squeeze(1)


class HybridSp8PoolSiLU(nn.Module):
    """Spatial 8ch (392) + global GAP/GMP of trunk y (192) -> LN -> MLP 584->96->1 (58.1k params)."""
    def __init__(self, ch=96):
        super().__init__()
        self.sp = nn.Sequential(nn.Conv2d(ch, 8, 1, bias=False), nn.BatchNorm2d(8), nn.SiLU(), nn.Flatten())
        self.head = nn.Sequential(
            nn.LayerNorm(8 * 49 + 2 * ch),
            nn.Linear(8 * 49 + 2 * ch, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

    def forward(self, y):
        s = self.sp(y)
        return self.head(torch.cat([s, y.mean(dim=(2, 3)), y.amax(dim=(2, 3))], dim=1)).squeeze(1)


class Conv3x3PoolSiLU(nn.Module):
    """Local 3x3 spatial conv (16ch) -> 4ch spatial + GAP/GMP -> MLP 228->64->1 (28.6k params)."""
    def __init__(self, ch=96):
        super().__init__()
        self.c3 = nn.Sequential(nn.Conv2d(ch, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.SiLU())
        self.sp = nn.Sequential(nn.Conv2d(16, 4, 1, bias=False), nn.BatchNorm2d(4), nn.SiLU(), nn.Flatten())
        self.mlp = nn.Sequential(
            nn.LayerNorm(4 * 49 + 32),
            nn.Linear(4 * 49 + 32, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, y):
        z = self.c3(y)
        feat = torch.cat([self.sp(z), z.mean(dim=(2, 3)), z.amax(dim=(2, 3))], dim=1)
        return self.mlp(feat).squeeze(1)


ARCHS = {
    "orig_4ch_relu": Orig4ChReLU,
    "spatial_8ch_silu": Spatial8ChSiLU,
    "gap_gmp_16ch": GapGmp16ChSiLU,
    "hybrid_sp8_pool": HybridSp8PoolSiLU,
    "conv3x3_pool": Conv3x3PoolSiLU,
}


class GroupCache:
    def __init__(self, npz_path):
        d = np.load(npz_path)
        self.y = torch.from_numpy(d["y"])  # [N, 96, 7, 7] fp16 tensor (no extra copy!)
        self.e_base = d["e_base"].astype(np.float32)
        self.t2v = d["t2v"].astype(np.float32)
        self.v0 = d["v0"].astype(np.float32)
        self.q = d["q"].astype(np.float32)
        self.n = d["n"].astype(np.float32)
        self.prior = d["prior"].astype(np.float32)
        self.gid = d["gid"].astype(np.int32)
        self.root_q = d["root_q"].astype(np.float32)
        self.G = int(self.gid.max()) + 1
        counts = np.bincount(self.gid, minlength=self.G)
        self.off = np.zeros(self.G + 1, dtype=np.int64)
        np.cumsum(counts, out=self.off[1:])
        # Precompute verified & unverified index lists per group for 5x faster subsampled training!
        self.ver_idx = []
        self.unv_idx = []
        for g in range(self.G):
            a, b = int(self.off[g]), int(self.off[g + 1])
            ng = self.n[a:b]
            self.ver_idx.append(a + np.flatnonzero(ng >= 2.0))
            self.unv_idx.append(a + np.flatnonzero(ng < 2.0))
        self.q_t = torch.from_numpy(self.q)
        self.v0_t = torch.from_numpy(self.v0)
        self.n_t = torch.from_numpy(self.n)

    def group_slice(self, g):
        return slice(int(self.off[g]), int(self.off[g + 1]))


def select_batch_indices(loss_name, ds, bg, rng):
    """Pre-selects ONLY rows needed by the loss BEFORE calling model(y) — 4x-5x faster!"""
    idx_list = []
    meta = []  # (start, end, n_ver)
    cur = 0
    for g in bg:
        a, b = int(ds.off[g]), int(ds.off[g + 1])
        vi = ds.ver_idx[g]
        ui = ds.unv_idx[g]
        if loss_name in ("boltz_all_005", "boltz_all_002", "boltz_all_003", "visits1", "val_bce_all"):
            # Full group (or cap huge 640-kid groups? Keep 100% exact full group!)
            rows = np.arange(a, b, dtype=np.int64)
            nv = len(vi)
        elif loss_name in ("boltz_ver_002", "boltz_ver_003", "boltz_ver_005"):
            if len(vi) < 2:
                continue
            rows = vi
            nv = len(vi)
        elif loss_name == "boltz_ver_neg_003":
            if len(vi) < 2:
                continue
            q_ref = float(ds.q[vi].max())
            bad_u = ui[ds.q[ui] < q_ref - 0.02]
            if len(bad_u) > 48:
                bad_u = rng.choice(bad_u, size=48, replace=False)
            rows = np.concatenate([vi, bad_u]) if len(bad_u) > 0 else vi
            nv = len(vi)
        elif loss_name in ("pairwise_ver", "val_bce_ver", "hybrid_val_boltz", "boost_fuse"):
            if len(vi) < 2:
                continue
            vi_use = vi if len(vi) <= 96 else rng.choice(vi, size=96, replace=False)
            unv_cap = 32 if loss_name in ("pairwise_ver", "val_bce_ver") else 48
            ui_use = ui if len(ui) <= unv_cap else rng.choice(ui, size=unv_cap, replace=False)
            rows = np.concatenate([vi_use, ui_use]) if len(ui_use) > 0 else vi_use
            nv = len(vi_use)
        else:
            raise ValueError(loss_name)
        idx_list.append(rows)
        meta.append((cur, cur + len(rows), nv))
        cur += len(rows)
    if not idx_list:
        return None, []
    return torch.from_numpy(np.concatenate(idx_list)), meta


def compute_loss_fast(loss_name, e, q, v0, n, meta):
    total = e.new_tensor(0.0)
    ng = 0
    for a, b, nv in meta:
        eg = e[a:b]
        qg = q[a:b]
        v0g = v0[a:b]
        ng_v = n[a:b]
        if b - a < 2:
            continue

        if loss_name == "boltz_all_005":
            tgt = F.softmax(qg / 0.05, dim=0)
            loss = -(tgt * F.log_softmax(eg, dim=0)).sum()
        elif loss_name == "boltz_all_002":
            tgt = F.softmax(qg / 0.02, dim=0)
            loss = -(tgt * F.log_softmax(eg, dim=0)).sum()
        elif loss_name == "boltz_all_003":
            tgt = F.softmax(qg / 0.03, dim=0)
            loss = -(tgt * F.log_softmax(eg, dim=0)).sum()
        elif loss_name == "visits1":
            m = (ng_v - 1.0).clamp(min=0.0)
            s = m.sum()
            tgt = m / s if s > 0 else ng_v / ng_v.sum().clamp(min=1e-9)
            loss = -(tgt * F.log_softmax(eg, dim=0)).sum()
        elif loss_name in ("boltz_ver_002", "boltz_ver_003", "boltz_ver_005"):
            tau = {"boltz_ver_002": 0.02, "boltz_ver_003": 0.03, "boltz_ver_005": 0.05}[loss_name]
            tgt = F.softmax(qg / tau, dim=0)
            loss = -(tgt * F.log_softmax(eg, dim=0)).sum()
        elif loss_name == "boltz_ver_neg_003":
            q_sub = qg.clone()
            if nv < (b - a):
                q_sub[nv:] -= 0.01
            tgt = F.softmax(q_sub / 0.03, dim=0)
            loss = -(tgt * F.log_softmax(eg, dim=0)).sum()
        elif loss_name == "pairwise_ver":
            qv, ev = qg[:nv], eg[:nv]
            dq = qv[:, None] - qv[None, :]
            de = ev[:, None] - ev[None, :]
            mask = dq > 0.015
            if not mask.any():
                continue
            w = dq[mask]
            loss_vv = (w * F.softplus(-de[mask])).sum() / w.sum().clamp(min=1e-6)
            if nv < (b - a):
                dq2 = qv[:, None] - qg[nv:][None, :]
                de2 = ev[:, None] - eg[nv:][None, :]
                m2 = dq2 > 0.04
                if m2.any():
                    w2 = dq2[m2]
                    loss_vu = (w2 * F.softplus(-de2[m2])).sum() / w2.sum().clamp(min=1e-6)
                    loss = 0.7 * loss_vv + 0.3 * loss_vu
                else:
                    loss = loss_vv
            else:
                loss = loss_vv
        elif loss_name == "val_bce_all":
            w = 1.0 + torch.log1p(ng_v)
            bce = F.binary_cross_entropy_with_logits(eg, qg.clamp(1e-4, 1 - 1e-4), reduction="none")
            loss = (w * bce).sum() / w.sum()
        elif loss_name == "val_bce_ver":
            w = torch.log2(ng_v.clamp(min=2.0))
            if nv < (b - a):
                w = w.clone()
                w[nv:] = 0.25
            bce = F.binary_cross_entropy_with_logits(eg, qg.clamp(1e-4, 1 - 1e-4), reduction="none")
            loss = (w * bce).sum() / w.sum()
        elif loss_name == "hybrid_val_boltz":
            # Calibrated win-prob logit E (sigmoid(E) ~ Q) + sharp Boltzmann ranking on verified & full subset!
            w = torch.log2(ng_v.clamp(min=2.0))
            if nv < (b - a):
                w = w.clone()
                w[nv:] = 0.25
            l_bce = (w * F.binary_cross_entropy_with_logits(eg, qg.clamp(1e-4, 1 - 1e-4), reduction="none")).sum() / w.sum()
            tgt_v = F.softmax(qg[:nv] / 0.03, dim=0)
            h_v = -(tgt_v * torch.log(tgt_v.clamp(min=1e-9))).sum()
            l_bv = -(tgt_v * F.log_softmax(eg[:nv] / 0.12, dim=0)).sum() - h_v
            tgt_a = F.softmax(qg / 0.025, dim=0)
            h_a = -(tgt_a * torch.log(tgt_a.clamp(min=1e-9))).sum()
            l_ba = -(tgt_a * F.log_softmax(eg / 0.10, dim=0)).sum() - h_a
            loss = l_bce + 0.15 * l_bv + 0.10 * l_ba
        elif loss_name == "boost_fuse":
            # Residual-aware / v0-complementary training (E still takes ONLY y at runtime!)
            w = torch.log2(ng_v.clamp(min=2.0))
            if nv < (b - a):
                w = w.clone()
                w[nv:] = 0.25
            l_bce = (w * F.binary_cross_entropy_with_logits(eg, qg.clamp(1e-4, 1 - 1e-4), reduction="none")).sum() / w.sum()
            wv = torch.log2(ng_v[:nv].clamp(min=2.0))
            p_e = torch.sigmoid(eg[:nv])
            v_fused = 0.75 * v0g[:nv] + 0.25 * p_e
            l_fuse_mse = (wv * (v_fused - qg[:nv]) ** 2).sum() / wv.sum()
            tgt_v = F.softmax(qg[:nv] / 0.03, dim=0)
            h_v = -(tgt_v * torch.log(tgt_v.clamp(min=1e-9))).sum()
            l_fuse_kl = -(tgt_v * F.log_softmax((0.75 * v0g[:nv] + 0.25 * p_e) / 0.03, dim=0)).sum() - h_v
            l_solo_kl = -(tgt_v * F.log_softmax(eg[:nv] / 0.12, dim=0)).sum() - h_v
            loss = 0.5 * l_bce + 25.0 * l_fuse_mse + 0.20 * l_fuse_kl + 0.10 * l_solo_kl
        else:
            raise ValueError(loss_name)

        total = total + loss
        ng += 1
    return total / max(ng, 1)


def train_head(arch_name, loss_name, ds, train_groups, epochs=8, batch_groups=16, lr=3e-3, wd=1e-4, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ARCHS[arch_name](96)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_steps = max(1, epochs * math.ceil(len(train_groups) / batch_groups))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    model.train()
    tg = np.array(train_groups, dtype=np.int32)
    for _ in range(epochs):
        rng.shuffle(tg)
        for i in range(0, len(tg), batch_groups):
            bg = tg[i : i + batch_groups]
            rows, meta = select_batch_indices(loss_name, ds, bg, rng)
            if rows is None:
                continue
            y_t = ds.y[rows].float()
            q_t = ds.q_t[rows]
            v0_t = ds.v0_t[rows]
            n_t = ds.n_t[rows]
            opt.zero_grad(set_to_none=True)
            e = model(y_t)
            loss = compute_loss_fast(loss_name, e, q_t, v0_t, n_t, meta)
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict_groups(model, ds, groups, batch_kids=4096):
    # Gather indices for all groups in one batched pass
    idx = np.concatenate([np.arange(int(ds.off[g]), int(ds.off[g + 1]), dtype=np.int64) for g in groups])
    out = np.empty(len(idx), dtype=np.float32)
    for a in range(0, len(idx), batch_kids):
        b = min(len(idx), a + batch_kids)
        out[a:b] = model(ds.y[idx[a:b]].float()).numpy()
    preds = {}
    cur = 0
    for g in groups:
        k = int(ds.off[g + 1] - ds.off[g])
        preds[g] = out[cur : cur + k]
        cur += k
    return preds


def partial_corr(x, y, z):
    def resid(a, b):
        b0 = b - b.mean()
        d = float(b0 @ b0)
        if d < 1e-12:
            return a - a.mean()
        a0 = a - a.mean()
        return a0 - (float(a0 @ b0) / d) * b0
    rx = resid(x, z)
    ry = resid(y, z)
    denom = math.sqrt(float((rx @ rx) * (ry @ ry)))
    return float(rx @ ry) / denom if denom > 1e-12 else 0.0


def evaluate_predictions(ds, groups, preds_by_group):
    """Computes full suite of standalone, orthogonal, calibration (raw AND root-mean-matched
    to eliminate constant-shift artifacts!), and fv=2 metrics."""
    r_all, r_n2, r_n4, r_n16 = [], [], [], []
    pr_all, pr_n2, pr_n4, pr_n16 = [], [], [], []
    w_rk_e, w_rk_v0 = [], []
    w_rk_mix = {lam: [] for lam in [0.005, 0.01, 0.02, 0.03, 0.05]}
    reg1_v0 = []
    reg1_mix = {lam: [] for lam in [0.005, 0.01, 0.02, 0.03, 0.05]}
    reg1_e = []
    e_stds = []

    # Calibration metrics (both raw AND mean-matched within-group!)
    mae_v0_n2, mae_v0_n4, mae_v0_n16 = [], [], []
    mae_e_n2, mae_e_n4, mae_e_n16 = [], [], []
    # Within-subset centered RMSE (invariant to constant shift!)
    crmse_v0_n4, crmse_v0_n16 = [], []
    ws = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    mae_fuse_n4 = {w: [] for w in ws}
    mae_mm_n4 = {w: [] for w in ws}
    crmse_fuse_n4 = {w: [] for w in ws}
    crmse_fuse_n16 = {w: [] for w in ws}

    w_rk_cal = {w: [] for w in [0.05, 0.10, 0.15, 0.20, 0.30]}
    reg1_cal = {w: [] for w in [0.05, 0.10, 0.15, 0.20, 0.30]}
    fv_stats = {ft: {"p_top": [], "p_top10": [], "p_unver": [], "eff_k": []} for ft in [0.12, 0.20, 0.35, 0.5, 1.0, 2.0]}

    for g in groups:
        sl = ds.group_slice(g)
        e = preds_by_group[g].astype(np.float64)
        q = ds.q[sl].astype(np.float64)
        v0 = ds.v0[sl].astype(np.float64)
        n = ds.n[sl].astype(np.float64)
        if len(q) < 5 or q.std() < 1e-6:
            continue

        esd = e.std()
        e_stds.append(esd)
        ez = (e - e.mean()) / max(esd, 1e-6)
        ep = 1.0 / (1.0 + np.exp(-np.clip(e, -20, 20)))
        ep_mm = np.clip(ep - ep.mean() + v0.mean(), 0.0, 1.0)

        win = int(np.argmax(q))
        qmax = q[win]
        rk = lambda sc: int((sc > sc[win]).sum()) + 1

        w_rk_e.append(rk(e))
        w_rk_v0.append(rk(v0))
        reg1_v0.append(qmax - q[int(np.argmax(v0))])
        reg1_e.append(qmax - q[int(np.argmax(e))])

        for lam in w_rk_mix:
            sc = v0 + lam * ez
            w_rk_mix[lam].append(rk(sc))
            reg1_mix[lam].append(qmax - q[int(np.argmax(sc))])
        for w in w_rk_cal:
            sc = (1.0 - w) * v0 + w * ep
            w_rk_cal[w].append(rk(sc))
            reg1_cal[w].append(qmax - q[int(np.argmax(sc))])

        for mask, r_list, pr_list in [
            (np.ones(len(q), bool), r_all, pr_all),
            (n >= 2.0, r_n2, pr_n2),
            (n >= 4.0, r_n4, pr_n4),
            (n >= 16.0, r_n16, pr_n16),
        ]:
            if mask.sum() >= 5 and q[mask].std() > 1e-6 and e[mask].std() > 1e-6:
                r_list.append(float(np.corrcoef(e[mask], q[mask])[0, 1]))
                pr_list.append(partial_corr(e[mask], q[mask], v0[mask]))

        m2, m4, m16 = n >= 2.0, n >= 4.0, n >= 16.0
        if m2.sum() >= 3:
            mae_v0_n2.append(float(np.abs(v0[m2] - q[m2]).mean()))
            mae_e_n2.append(float(np.abs(ep[m2] - q[m2]).mean()))
        if m4.sum() >= 4:
            qm, vm, em, emm = q[m4], v0[m4], ep[m4], ep_mm[m4]
            mae_v0_n4.append(float(np.abs(vm - qm).mean()))
            mae_e_n4.append(float(np.abs(em - qm).mean()))
            crmse_v0_n4.append(float(np.sqrt(np.mean(((vm - vm.mean()) - (qm - qm.mean())) ** 2))))
            for w in ws:
                vf = (1 - w) * vm + w * em
                vfm = (1 - w) * vm + w * emm
                mae_fuse_n4[w].append(float(np.abs(vf - qm).mean()))
                mae_mm_n4[w].append(float(np.abs(vfm - qm).mean()))
                crmse_fuse_n4[w].append(float(np.sqrt(np.mean(((vf - vf.mean()) - (qm - qm.mean())) ** 2))))
        if m16.sum() >= 4:
            qm, vm, em = q[m16], v0[m16], ep[m16]
            mae_v0_n16.append(float(np.abs(vm - qm).mean()))
            mae_e_n16.append(float(np.abs(em - qm).mean()))
            crmse_v0_n16.append(float(np.sqrt(np.mean(((vm - vm.mean()) - (qm - qm.mean())) ** 2))))
            for w in ws:
                vf = (1 - w) * vm + w * em
                crmse_fuse_n16[w].append(float(np.sqrt(np.mean(((vf - vf.mean()) - (qm - qm.mean())) ** 2))))

        order_q = np.argsort(-q)
        top10_q = order_q[:10]
        unv = n <= 1.001
        for ft in fv_stats:
            z = (e - e.max()) / ft
            p = np.exp(np.clip(z, -60, 0))
            p /= p.sum()
            fv_stats[ft]["p_top"].append(float(p[win]))
            fv_stats[ft]["p_top10"].append(float(p[top10_q].sum()))
            fv_stats[ft]["p_unver"].append(float(p[unv].sum()))
            fv_stats[ft]["eff_k"].append(float(1.0 / (p * p).sum()))

    t10 = lambda rks: 100.0 * np.mean([r <= 10 for r in rks]) if rks else 0.0
    best_lam = min(w_rk_mix, key=lambda l: (np.median(w_rk_mix[l]), np.mean(reg1_mix[l])))
    best_w_crmse = min(crmse_fuse_n4, key=lambda w: np.mean(crmse_fuse_n4[w]))
    best_w_rk = min(w_rk_cal, key=lambda w: (np.median(w_rk_cal[w]), np.mean(reg1_cal[w])))

    return {
        "n_groups": len(w_rk_e),
        "e_sd_med": float(np.median(e_stds)),
        "r_all": float(np.mean(r_all)), "r_n2": float(np.mean(r_n2)), "r_n4": float(np.mean(r_n4)),
        "r_n16": float(np.mean(r_n16)) if r_n16 else float("nan"),
        "pr_all": float(np.mean(pr_all)), "pr_n2": float(np.mean(pr_n2)), "pr_n4": float(np.mean(pr_n4)),
        "pr_n16": float(np.mean(pr_n16)) if pr_n16 else float("nan"),
        "v0_W_T10": t10(w_rk_v0), "v0_W_MedRk": float(np.median(w_rk_v0)), "v0_reg1": float(np.mean(reg1_v0)),
        "E_W_T10": t10(w_rk_e), "E_W_MedRk": float(np.median(w_rk_e)), "E_reg1": float(np.mean(reg1_e)),
        "mix_best_lam": best_lam, "mix_W_T10": t10(w_rk_mix[best_lam]), "mix_W_MedRk": float(np.median(w_rk_mix[best_lam])), "mix_reg1": float(np.mean(reg1_mix[best_lam])),
        "cal_best_w": best_w_rk, "cal_W_T10": t10(w_rk_cal[best_w_rk]), "cal_W_MedRk": float(np.median(w_rk_cal[best_w_rk])), "cal_reg1": float(np.mean(reg1_cal[best_w_rk])),
        "mae_v0_n2": float(np.mean(mae_v0_n2)), "mae_v0_n4": float(np.mean(mae_v0_n4)),
        "mae_e_n2": float(np.mean(mae_e_n2)), "mae_e_n4": float(np.mean(mae_e_n4)),
        "crmse_v0_n4": float(np.mean(crmse_v0_n4)), "crmse_v0_n16": float(np.mean(crmse_v0_n16)) if crmse_v0_n16 else float("nan"),
        "crmse_best_w": best_w_crmse,
        "crmse_fuse_n4": float(np.mean(crmse_fuse_n4[best_w_crmse])),
        "crmse_fuse_n16": float(np.mean(crmse_fuse_n16[best_w_crmse])) if crmse_fuse_n16[best_w_crmse] else float("nan"),
        "mae_mm_n4": float(np.mean(mae_mm_n4[best_w_crmse])),
        "fv_stats": {str(ft): {k: float(np.mean(v)) for k, v in d.items()} for ft, d in fv_stats.items()},
    }


_FORK_DS = None


def _cv_fold_worker(args):
    arch_name, loss_name, tr_g, val_g, epochs, lr, seed = args
    torch.set_num_threads(2)
    model = train_head(arch_name, loss_name, _FORK_DS, tr_g, epochs=epochs, batch_groups=8, lr=lr, seed=seed)
    return predict_groups(model, _FORK_DS, val_g)


def run_cv_experiment(ds, arch_name, loss_name, folds=5, epochs=6, lr=4e-3, parallel=True):
    global _FORK_DS
    t0 = time.time()
    all_g = np.arange(ds.G)
    tasks = []
    for f in range(folds):
        val_g = all_g[f::folds].tolist()
        tr_g = [g for g in all_g.tolist() if g % folds != f]
        tasks.append((arch_name, loss_name, tr_g, val_g, epochs, lr, 100 + f))
    oof_preds = {}
    if parallel and folds > 1:
        _FORK_DS = ds
        ctx = mp.get_context("fork")
        with ctx.Pool(folds) as pool:
            parts = pool.map(_cv_fold_worker, tasks)
        _FORK_DS = None
        for p in parts:
            oof_preds.update(p)
    else:
        for t in tasks:
            model = train_head(t[0], t[1], ds, t[2], epochs=t[4], batch_groups=8, lr=t[5], seed=t[6])
            oof_preds.update(predict_groups(model, ds, t[3]))
    res = evaluate_predictions(ds, all_g.tolist(), oof_preds)
    res["arch"] = arch_name
    res["loss"] = loss_name
    res["secs"] = round(time.time() - t0, 1)
    return res, oof_preds


def run_cross_gen(ds_train, ds_test, arch_name, loss_name, epochs=8, lr=4e-3):
    t0 = time.time()
    torch.set_num_threads(6)
    model = train_head(arch_name, loss_name, ds_train, list(range(ds_train.G)), epochs=epochs, batch_groups=8, lr=lr, seed=42)
    preds = predict_groups(model, ds_test, list(range(ds_test.G)))
    res = evaluate_predictions(ds_test, list(range(ds_test.G)), preds)
    res["arch"] = arch_name
    res["loss"] = loss_name
    res["secs"] = round(time.time() - t0, 1)
    return res, model, preds


def print_row(tag, r):
    print(
        f"{tag:26s} | pr(n2/n4/n16)={r['pr_n2']:+.3f}/{r['pr_n4']:+.3f}/{r['pr_n16']:+.3f} | "
        f"E:T10={r['E_W_T10']:4.1f}% rk={r['E_W_MedRk']:4.1f} | "
        f"zMix:T10={r['mix_W_T10']:4.1f}% rk={r['mix_W_MedRk']:4.1f} reg1={r['mix_reg1']:.4f}(l={r['mix_best_lam']}) | "
        f"cal:T10={r['cal_W_T10']:4.1f}% rk={r['cal_W_MedRk']:4.1f}(w={r['cal_best_w']}) | "
        f"cRMSE_n4:{r['crmse_v0_n4']:.4f}->{r['crmse_fuse_n4']:.4f}(w={r['crmse_best_w']}) eMAE={r['mae_e_n4']:.4f} | sd={r['e_sd_med']:.2f} ({r.get('secs',0):.0f}s)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", required=True)
    ap.add_argument("--test-cache", default=None)
    ap.add_argument("--mode", choices=["loss_sweep", "arch_sweep", "cross_gen", "full"], default="full")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    ds_tr = GroupCache(args.train_cache)
    print(f"Loaded train cache {args.train_cache}: G={ds_tr.G}, N={len(ds_tr.q):,}", flush=True)

    base_e = {g: ds_tr.e_base[ds_tr.group_slice(g)] for g in range(ds_tr.G)}
    t2v_clip = np.clip(ds_tr.t2v, 1e-4, 1 - 1e-4)
    base_t2v = {g: np.log(t2v_clip[ds_tr.group_slice(g)] / (1 - t2v_clip[ds_tr.group_slice(g)])) for g in range(ds_tr.G)}
    r_eb = evaluate_predictions(ds_tr, list(range(ds_tr.G)), base_e)
    r_t2v = evaluate_predictions(ds_tr, list(range(ds_tr.G)), base_t2v)
    print(f"\n=== BASELINES on {os.path.basename(args.train_cache)} (v0: W_T10={r_eb['v0_W_T10']:.1f}%, MedRk={r_eb['v0_W_MedRk']:.1f}, reg1={r_eb['v0_reg1']:.4f}, cRMSE_n4={r_eb['crmse_v0_n4']:.4f}, MAE_n4={r_eb['mae_v0_n4']:.4f}) ===")
    print_row("E_base (gen1366)", r_eb)
    print_row("T2V_logit (sv[:,0])", r_t2v)

    results = {"train_baselines": {"E_base": r_eb, "T2V": r_t2v}}
    losses = [
        "boltz_all_005", "boltz_all_002", "boltz_ver_005", "boltz_ver_003",
        "boltz_ver_neg_003", "pairwise_ver", "visits1",
        "val_bce_all", "val_bce_ver", "hybrid_val_boltz", "boost_fuse",
    ]

    if args.mode in ("loss_sweep", "full"):
        print(f"\n=== {args.folds}-FOLD GROUP-DISJOINT CV: LOSS SWEEP (arch=spatial_8ch_silu, epochs={args.epochs}) ===", flush=True)
        results["loss_cv"] = {}
        for loss_name in losses:
            res, _ = run_cv_experiment(ds_tr, "spatial_8ch_silu", loss_name, folds=args.folds, epochs=args.epochs)
            results["loss_cv"][loss_name] = res
            print_row(loss_name, res)

    if args.mode in ("arch_sweep", "full"):
        print(f"\n=== {args.folds}-FOLD GROUP-DISJOINT CV: ARCH SWEEP (boltz_ver_neg_003 & hybrid_val_boltz) ===", flush=True)
        results["arch_cv"] = {}
        for loss_name in ["boltz_ver_neg_003", "hybrid_val_boltz"]:
            for arch_name in ARCHS:
                res, _ = run_cv_experiment(ds_tr, arch_name, loss_name, folds=args.folds, epochs=args.epochs)
                key = f"{arch_name}__{loss_name}"
                results["arch_cv"][key] = res
                print_row(f"{arch_name[:13]}/{loss_name[:11]}", res)

    if args.test_cache and args.mode in ("cross_gen", "full"):
        ds_te = GroupCache(args.test_cache)
        print(f"\n=== CROSS-GEN TRANSFER: Train {os.path.basename(args.train_cache)} -> Test {os.path.basename(args.test_cache)} (G={ds_te.G}) ===", flush=True)
        base_e_te = {g: ds_te.e_base[ds_te.group_slice(g)] for g in range(ds_te.G)}
        r_eb_te = evaluate_predictions(ds_te, list(range(ds_te.G)), base_e_te)
        print(f"Test v0: W_T10={r_eb_te['v0_W_T10']:.1f}%, MedRk={r_eb_te['v0_W_MedRk']:.1f}, reg1={r_eb_te['v0_reg1']:.4f}, cRMSE_n4={r_eb_te['crmse_v0_n4']:.4f}")
        print_row("Test E_base (gen1366)", r_eb_te)
        results["cross_gen"] = {"E_base": r_eb_te}
        for arch_name, loss_name in [
            ("orig_4ch_relu", "boltz_all_005"),
            ("spatial_8ch_silu", "boltz_all_005"),
            ("spatial_8ch_silu", "boltz_all_002"),
            ("spatial_8ch_silu", "boltz_ver_003"),
            ("spatial_8ch_silu", "boltz_ver_neg_003"),
            ("spatial_8ch_silu", "pairwise_ver"),
            ("spatial_8ch_silu", "val_bce_ver"),
            ("spatial_8ch_silu", "hybrid_val_boltz"),
            ("spatial_8ch_silu", "boost_fuse"),
            ("hybrid_sp8_pool", "hybrid_val_boltz"),
            ("hybrid_sp8_pool", "boost_fuse"),
            ("conv3x3_pool", "hybrid_val_boltz"),
        ]:
            res, _, _ = run_cross_gen(ds_tr, ds_te, arch_name, loss_name, epochs=10)
            key = f"{arch_name}__{loss_name}"
            results["cross_gen"][key] = res
            print_row(f"{arch_name[:12]}/{loss_name[:13]}", res)

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {args.out_json}")


if __name__ == "__main__":
    main()
