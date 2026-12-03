"""CPU-only verification suite for Phase 4 upgrades in minions_lattice_learner.py:
  1. Vectorized `pairwise_ver` chunk loss: exact numerical parity (< 1e-5 loss & grad diff)
     vs original 128-iter Python loop on synthetic edge cases AND real `gen430` t1e batch
     (energy_batch=128, chunk_kids=1024 AND chunk_kids=4096) + CPU speedup measurement.
  2. Canonical board-state `board_state_holdout_mask` (--hash-holdout): eliminates 21.24% -> 0.00%
     exact-duplicate T1 position leakage on real `gen419..430` while keeping ~5% holdout, plus
     0.00% root-board overlap on T2 and T1E and cross-stream split consistency.
  3. Persistent AdamW optimizer state (`opt.pt`, `--opt-init`, `--opt-warm-schedule`),
     `--adam-no-decay-1d`, Surgery A / config mismatch clean reset, and `grad_norm_mean`/`max` logging.
  4. Real `gen430` 2-step CPU smoke test combining `--t2-per-record-norm`, `--t2-stage-weights 1.0,1.0,1.0`,
     `--swa-start 0.5`, `--t1-batch 256`, `--energy-chunk-kids 4096`, `--freeze-bn`, `--adam-no-decay-1d`,
     `opt.pt` save & warm reload, and ONNX export parity (`tier1.onnx` + `tier2.onnx`).

Strictly CPU-only (forces CUDA_VISIBLE_DEVICES="" before importing torch).
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MINIONS_N", "10")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L
from minions_steps_learner import REC_DTYPE, load_chunks


LEARNER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minions_lattice_learner.py")
BOARD10_DIR = "/home/matir/playground/data/models/minions/board10"
GEN430_DATA = os.path.join(BOARD10_DIR, "data", "gen430")
GEN430_NET = os.path.join(BOARD10_DIR, "nets", "gen430")


def _cpu_env():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MINIONS_N"] = str(L.N)
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    return env


def _orig_pairwise_ver_chunk_loss(
    e_all,
    q_all,
    counts_c,
    nvers_c,
    nbads_c,
    ng,
    pair_rel=False,
    tau2_all=None,
    wf_weight=0.0,
    wf_dq=0.006,
    planes=None,
    energy_l2=0.0,
    v0_w=0.0,
    v0_tau=0.05,
    vis_all=None,
    sv_all=None,
):
    """Exact copy of the original pre-vectorization Python loop (minions_lattice_learner.py:2675-2736)."""
    fates_all = L._lview_fates_key(planes) if wf_weight > 0.0 else None
    c_ce = e_all.new_tensor(0.0)
    lo = 0
    for cnt_k, nv_k, nb_k in zip(counts_c, nvers_c, nbads_c):
        hi = lo + cnt_k
        eg = e_all[lo:hi]
        qg = q_all[lo:hi]
        tg = tau2_all[lo:hi] if pair_rel else None
        fg = fates_all[lo : lo + nv_k] if fates_all is not None else None
        vg = vis_all[lo:hi] if v0_w > 0.0 else None
        svg = sv_all[lo:hi] if v0_w > 0.0 else None
        lo = hi
        qv, ev = qg[:nv_k], eg[:nv_k]
        dq = qv[:, None] - qv[None, :]
        de = ev[:, None] - ev[None, :]
        if pair_rel:
            tv = tg[:nv_k]
            rel_denom = torch.sqrt(tv[:, None] + tv[None, :] + 0.0016)
            w = torch.where(dq > 0.015, dq / rel_denom, 0.0)
        else:
            rel_denom = None
            w = torch.where(dq > 0.015, dq, 0.0)
        sp = F.softplus(-de)
        w_sum = w.sum()
        loss_all = (w * sp).sum() / w_sum.clamp(min=1e-6)
        if wf_weight > 0.0:
            same_fate = (fg[:, None, :] == fg[None, :, :]).all(dim=-1)
            wf_mask = same_fate & (dq > wf_dq)
            if pair_rel:
                w_wf = torch.where(wf_mask, dq / rel_denom, 0.0)
            else:
                w_wf = torch.where(wf_mask, dq, 0.0)
            w_wf_sum = w_wf.sum()
            loss_wf = (w_wf * sp).sum() / w_wf_sum.clamp(min=1e-6)
            loss_vv = torch.where(
                w_wf_sum > 0,
                torch.where(w_sum > 0, (1.0 - wf_weight) * loss_all + wf_weight * loss_wf, loss_wf),
                loss_all,
            )
        else:
            loss_vv = loss_all
        if nb_k > 0:
            u_end = nv_k + nb_k
            dq2 = qv[:, None] - qg[nv_k:u_end][None, :]
            de2 = ev[:, None] - eg[nv_k:u_end][None, :]
            if pair_rel:
                w2 = torch.where(dq2 > 0.04, dq2 / torch.sqrt(tv[:, None] + tg[nv_k:u_end][None, :] + 0.0016), 0.0)
            else:
                w2 = torch.where(dq2 > 0.04, dq2, 0.0)
            w2_sum = w2.sum()
            loss_vu = (w2 * F.softplus(-de2)).sum() / w2_sum.clamp(min=1e-6)
            lg_k = torch.where(w2_sum > 0, 0.7 * loss_vv + 0.3 * loss_vu, loss_vv)
        else:
            lg_k = loss_vv
        if energy_l2 > 0.0:
            lg_k = lg_k + energy_l2 * ev.pow(2).mean()
        if v0_w > 0.0:
            v0_m = (vg == 1.0) & torch.isfinite(svg)
            if int(v0_m.sum().item()) >= 2:
                lg_k = lg_k + v0_w * L._energy_v0_kl(eg[v0_m], svg[v0_m], v0_tau)
        c_ce = c_ce + lg_k
    return c_ce / ng


def test_pairwise_ver_synthetic_parity():
    """Verify vectorized `_pairwise_ver_chunk_loss` matches original loop across all flag combos & edge cases."""
    torch.manual_seed(42)
    # 6 groups covering edge cases:
    # g0: normal ver + bad + extra v0 (3 v0)
    # g1: nb_k = 0 (no bad unverified), 1 v0 row (ignored by v0_kl)
    # g2: all qv within 0.010 -> w_sum==0, wf_mask active for dq>0.006 -> tests w_sum==0 & w_wf_sum>0
    # g3: distinct fates -> w_wf_sum==0, w_sum>0
    # g4: bad unverified all have dq2 <= 0.04 -> w2_sum==0
    # g5: large group (nv=40, nb=20, extra_v0=10) with NaN sv on some v0 rows
    nvers = [6, 4, 5, 4, 3, 40]
    nbads = [4, 0, 2, 3, 3, 20]
    extras = [3, 1, 0, 2, 0, 10]
    counts = [nv + nb + ex for nv, nb, ex in zip(nvers, nbads, extras)]
    M = sum(counts)
    G = len(counts)

    q_parts, vis_parts, sv_parts = [], [], []
    planes = torch.zeros(M, L.SPARSE_PLANES, L.N, L.N)
    lo = 0
    for gi, (nv, nb, ex, cnt) in enumerate(zip(nvers, nbads, extras, counts)):
        if gi == 2:
            qv = torch.tensor([0.500, 0.509, 0.501, 0.508, 0.502])
        else:
            qv = torch.linspace(0.30, 0.70, nv)
        qb = torch.full((nb,), 0.69) if gi == 4 else torch.linspace(0.10, 0.25, nb)
        qe = torch.full((ex,), float("nan"))  # extra v0 rows may have NaN q
        q_parts.append(torch.cat([qv, qb, qe]))
        vis_parts.append(torch.cat([torch.arange(2, 2 + nv, dtype=torch.float32), torch.ones(nb), torch.ones(ex)]))
        sv = torch.linspace(0.2, 0.8, cnt)
        if gi == 5 and ex >= 2:
            sv[-2] = float("nan")
        sv_parts.append(sv)
        # Set fate planes 13..16
        for r in range(nv):
            if gi == 3:
                planes[lo + r, L.LV_FATE + (r % 3), 0, r] = 1.0
            elif gi == 2:
                planes[lo + r, L.LV_FATE, 1, 2] = 1.0
            else:
                planes[lo + r, L.LV_FATE + ((r // 2) % 3), (r // 2) % L.N, (r // 2) % L.N] = 1.0
        lo += cnt

    q_all = torch.cat(q_parts)
    vis_all = torch.cat(vis_parts)
    sv_all = torch.cat(sv_parts)
    tau2_all = 0.032 / (vis_all - 1.0).clamp(min=1.0).pow(0.53)
    grp_dev = torch.repeat_interleave(torch.arange(G, dtype=torch.int64), torch.tensor(counts, dtype=torch.int64))
    e_base = torch.randn(M, dtype=torch.float32) * 2.0

    max_l_diff = 0.0
    max_g_diff = 0.0
    for pair_rel in (False, True):
        for wf_weight in (0.0, 0.3, 1.0):
            for energy_l2 in (0.0, 0.01):
                for v0_w in (0.0, 0.15):
                    e1 = e_base.clone().requires_grad_(True)
                    e2 = e_base.clone().requires_grad_(True)
                    l_orig = _orig_pairwise_ver_chunk_loss(
                        e1, q_all, counts, nvers, nbads, G,
                        pair_rel=pair_rel, tau2_all=tau2_all if pair_rel else None,
                        wf_weight=wf_weight, wf_dq=0.006, planes=planes if wf_weight > 0 else None,
                        energy_l2=energy_l2, v0_w=v0_w, v0_tau=0.05,
                        vis_all=vis_all if (pair_rel or v0_w > 0) else None,
                        sv_all=sv_all if v0_w > 0 else None,
                    )
                    l_vec = L._pairwise_ver_chunk_loss(
                        e2, q_all, counts, nvers, nbads, G,
                        pair_rel=pair_rel, tau2_all=tau2_all if pair_rel else None,
                        wf_weight=wf_weight, wf_dq=0.006, planes=planes if wf_weight > 0 else None,
                        energy_l2=energy_l2, v0_w=v0_w, v0_tau=0.05,
                        vis_all=vis_all if (pair_rel or v0_w > 0) else None,
                        sv_all=sv_all if v0_w > 0 else None,
                        grp_dev=grp_dev,
                    )
                    l_orig.backward()
                    l_vec.backward()
                    assert torch.isfinite(l_vec) and torch.isfinite(e2.grad).all()
                    ld = float((l_orig - l_vec).abs().item())
                    gd = float((e1.grad - e2.grad).abs().max().item())
                    max_l_diff = max(max_l_diff, ld)
                    max_g_diff = max(max_g_diff, gd)
                    assert ld < 1e-6, (pair_rel, wf_weight, energy_l2, v0_w, ld)
                    assert gd < 1e-6, (pair_rel, wf_weight, energy_l2, v0_w, gd)

    # Also test B == 0 (all groups have nb_k == 0)
    nbads_zero = [0] * G
    e1 = e_base.clone().requires_grad_(True)
    e2 = e_base.clone().requires_grad_(True)
    l_orig = _orig_pairwise_ver_chunk_loss(e1, q_all, counts, nvers, nbads_zero, G, pair_rel=True, tau2_all=tau2_all, wf_weight=0.3, planes=planes)
    l_vec = L._pairwise_ver_chunk_loss(e2, q_all, counts, nvers, nbads_zero, G, pair_rel=True, tau2_all=tau2_all, wf_weight=0.3, planes=planes, grp_dev=grp_dev)
    l_orig.backward()
    l_vec.backward()
    assert float((l_orig - l_vec).abs().item()) < 1e-6
    assert float((e1.grad - e2.grad).abs().max().item()) < 1e-6

    print(f"[PASS] test_pairwise_ver_synthetic_parity (25 configs; max_loss_diff={max_l_diff:.2e}, max_grad_diff={max_g_diff:.2e})")


def test_pairwise_ver_gen430_parity_and_speedup():
    """Verify real gen430 t1e batch (energy_batch=128, chunk_kids=1024 AND 4096) parity (<1e-5) & CPU speedup."""
    if not os.path.isdir(GEN430_DATA) or not os.path.isdir(GEN430_NET):
        print("[SKIP] test_pairwise_ver_gen430_parity_and_speedup (gen430 missing)")
        return
    es, _, _ = L.ESet.from_dirs([GEN430_DATA], "cpu", min_visits=600)
    assert es.n >= 128, f"Expected >=128 groups in gen430 t1e, got {es.n}"
    g_cpu = torch.arange(128, dtype=torch.int64)

    # Load real gen430 weights (or tiny proxy if needed; using real gen430 for exact parity!)
    import minions_steps_learner as _sl
    saved_sl = (_sl.NORM, _sl.GPOOL, _sl.GPOOL_SE)
    try:
        _sl.NORM = "bn"
        _sl.GPOOL = True
        _sl.GPOOL_SE = True
        net1 = L.build_t1("pos:128x10").eval()
        net1.load_state_dict(torch.load(os.path.join(GEN430_NET, "net.pt"), map_location="cpu"))
        trunk = L.Trunk(net1, update_unused_head_bn=True).eval()
        t2 = L.T2Net(128, 48, 6, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True).eval()
        t2.load_state_dict(torch.load(os.path.join(GEN430_NET, "t2.pt"), map_location="cpu"))
    finally:
        _sl.NORM, _sl.GPOOL, _sl.GPOOL_SE = saved_sl

    saved_et = dict(L.ENERGY_TARGET)
    try:
        L.ENERGY_TARGET.update(
            kind="pairwise_ver",
            tau=0.05,
            strat_top=32,
            pair_rel=True,
            within_fate_weight=0.3,
            within_fate_dq=0.006,
            l2=0.0,
            v0_distill_weight=0.0,
            v0_tau=0.05,
        )
        # Pre-sample the exact subset batch once so we can compare both full energy_loss AND loss-kernel speed.
        rng = np.random.default_rng(12345)
        kept_g, counts, nvers, rows_parts = L._energy_subset_batch(es, g_cpu, "pairwise_ver", rng)
        nbads = [c - nv for c, nv in zip(counts, nvers)]
        ng = len(kept_g)
        cnt_cpu = torch.tensor(counts, dtype=torch.int64)

        # Precompute forward energies once (so we test both full energy_loss with real t2.ehead grads AND pure loss-kernel timing)
        with torch.no_grad():
            rx = es.x_cpu(es.root_cpu[kept_g])
            h_root = trunk.forward_trunk(rx)

        for chunk_kids in (1024, 4096):
            ranges = L.energy_chunks(cnt_cpu, chunk_kids)
            # 1) Full end-to-end energy_loss parity (loss + all t2.ehead parameter grads)
            # Run vectorized via L.energy_loss directly:
            for p in t2.parameters():
                p.grad = None
            L.ENERGY_TARGET["rng"] = np.random.default_rng(12345)
            loss_vec, _ = L.energy_loss(trunk, t2, es, g_cpu, grad_trunk=False, max_kids=chunk_kids, backward_scale=1.0, detach_body=True)
            grads_vec = {n: p.grad.detach().clone() for n, p in t2.ehead.named_parameters() if p.grad is not None}

            # Run exact original loop on the same forward pass:
            for p in t2.parameters():
                p.grad = None
            loss_orig = torch.zeros(())
            for a, b in ranges:
                cc_cpu = cnt_cpu[a:b]
                grp_cpu = torch.repeat_interleave(torch.arange(b - a, dtype=torch.int64), cc_cpu)
                rows_cpu = torch.from_numpy(np.concatenate(rows_parts[a:b]).astype(np.int64, copy=False))
                planes, scal = es.planes_scal_cpu(rows_cpu)
                e = t2.forward_energy(h_root[a:b], grp_cpu, planes, scal, detach=True)
                q_all = es.q[rows_cpu].float()
                vis_all = es.visits[rows_cpu].float()
                tau2_all = 0.032 / (vis_all - 1.0).clamp(min=1.0).pow(0.53)
                c_ce = _orig_pairwise_ver_chunk_loss(
                    e.float(), q_all, counts[a:b], nvers[a:b], nbads[a:b], ng,
                    pair_rel=True, tau2_all=tau2_all, wf_weight=0.3, wf_dq=0.006, planes=planes,
                )
                c_ce.backward()
                loss_orig = loss_orig + c_ce.detach()
            grads_orig = {n: p.grad.detach().clone() for n, p in t2.ehead.named_parameters() if p.grad is not None}

            loss_diff = float((loss_vec - loss_orig).abs().item())
            max_grad_diff = max(float((grads_vec[n] - grads_orig[n]).abs().max().item()) for n in grads_orig)
            assert loss_diff < 1e-5, f"chunk_kids={chunk_kids}: loss_diff={loss_diff}"
            assert max_grad_diff < 1e-5, f"chunk_kids={chunk_kids}: max_grad_diff={max_grad_diff}"

            # 2) Pure pairwise_ver loss+backward kernel CPU timing (excluding conv forward)
            chunk_inputs = []
            for a, b in ranges:
                cc_cpu = cnt_cpu[a:b]
                grp_cpu = torch.repeat_interleave(torch.arange(b - a, dtype=torch.int64), cc_cpu)
                rows_cpu = torch.from_numpy(np.concatenate(rows_parts[a:b]).astype(np.int64, copy=False))
                planes, scal = es.planes_scal_cpu(rows_cpu)
                with torch.no_grad():
                    e_val = t2.forward_energy(h_root[a:b], grp_cpu, planes, scal, detach=True).float()
                q_all = es.q[rows_cpu].float()
                vis_all = es.visits[rows_cpu].float()
                tau2_all = 0.032 / (vis_all - 1.0).clamp(min=1.0).pow(0.53)
                chunk_inputs.append((e_val, q_all, counts[a:b], nvers[a:b], nbads[a:b], tau2_all, planes, grp_cpu))

            # Warmup 1 pass
            for e_val, q_all, cc, nv, nb, tau2_all, planes, grp_cpu in chunk_inputs:
                et = e_val.clone().requires_grad_(True)
                L._pairwise_ver_chunk_loss(et, q_all, cc, nv, nb, ng, pair_rel=True, tau2_all=tau2_all, wf_weight=0.3, wf_dq=0.006, planes=planes, grp_dev=grp_cpu).backward()

            n_rep = 5
            t0 = time.perf_counter()
            for _ in range(n_rep):
                for e_val, q_all, cc, nv, nb, tau2_all, planes, grp_cpu in chunk_inputs:
                    et = e_val.clone().requires_grad_(True)
                    _orig_pairwise_ver_chunk_loss(et, q_all, cc, nv, nb, ng, pair_rel=True, tau2_all=tau2_all, wf_weight=0.3, wf_dq=0.006, planes=planes).backward()
            dt_orig = (time.perf_counter() - t0) / n_rep

            t0 = time.perf_counter()
            for _ in range(n_rep):
                for e_val, q_all, cc, nv, nb, tau2_all, planes, grp_cpu in chunk_inputs:
                    et = e_val.clone().requires_grad_(True)
                    L._pairwise_ver_chunk_loss(et, q_all, cc, nv, nb, ng, pair_rel=True, tau2_all=tau2_all, wf_weight=0.3, wf_dq=0.006, planes=planes, grp_dev=grp_cpu).backward()
            dt_vec = (time.perf_counter() - t0) / n_rep

            speedup = dt_orig / max(dt_vec, 1e-9)
            print(
                f"[PASS] test_pairwise_ver_gen430 (chunk_kids={chunk_kids}, chunks={len(ranges)}, ng={ng}): "
                f"loss={loss_vec.item():.6f}, loss_diff={loss_diff:.2e}, max_grad_diff={max_grad_diff:.2e}, "
                f"kernel_cpu={dt_orig*1e3:.1f}ms -> {dt_vec*1e3:.1f}ms ({speedup:.2f}x speedup)"
            )
    finally:
        L.ENERGY_TARGET.clear()
        L.ENERGY_TARGET.update(saved_et)


def test_board_state_holdout_synthetic():
    """Verify canonical board-state hashing invariants (permutation, junk tail, -0.0, feature 0 vs pad)."""
    n_max = L.MAX_ACTIVE
    # Two identical boards with permuted active[:n_active], different junk in active[n_active:], -0.0 vs +0.0
    act = np.zeros((4, n_max), dtype=np.uint16)
    n_act = np.array([4, 4, 3, 4], dtype=np.uint8)
    scal = np.zeros((4, L.N_SCALARS), dtype=np.float32)

    act[0, :4] = [0, 500, 12, 999]
    act[0, 4:] = 12345  # junk beyond n_active
    scal[0, 0] = 0.0
    scal[0, 1] = 1.5

    act[1, :4] = [999, 12, 0, 500]  # permuted
    act[1, 4:] = 777  # different junk beyond n_active
    scal[1, 0] = -0.0  # negative zero
    scal[1, 1] = 1.5

    # Board 2 omits feature 0 (ensuring feature 0 != inactive padding!)
    act[2, :3] = [500, 12, 999]
    scal[2, 1] = 1.5

    # Board 3 identical to board 0/1
    act[3, :4] = [12, 0, 999, 500]
    scal[3, 1] = 1.5

    # Test across multiple moduli to be certain hashes match identically for 0, 1, 3
    for mod in (2, 3, 5, 7, 11, 20, 97):
        m = L.board_state_holdout_mask(act, n_act, scal, mod)
        assert m[0] == m[1] == m[3], f"Identical canonical boards got different masks at mod={mod}: {m}"

    # Verify board 2 (missing feature 0) has a DIFFERENT raw hash from board 0
    m2_diff = any(
        L.board_state_holdout_mask(act[[0, 2]], n_act[[0, 2]], scal[[0, 2]], mod)[0]
        != L.board_state_holdout_mask(act[[0, 2]], n_act[[0, 2]], scal[[0, 2]], mod)[1]
        for mod in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31)
    )
    assert m2_diff, "Board missing feature 0 collided with board containing feature 0!"
    print("[PASS] test_board_state_holdout_synthetic (permutation, junk tail, -0.0, feature-0 safety)")


def test_board_state_holdout_gen419_430():
    """Verify exact T1 train/holdout overlap drops from 21.24% -> 0.00% on real gen419..430 data."""
    dirs = [os.path.join(BOARD10_DIR, "data", f"gen{g}") for g in range(419, 431)]
    if not all(os.path.isdir(d) for d in dirs):
        print("[SKIP] test_board_state_holdout_gen419_430 (gen419..430 missing)")
        return
    r1, _, _ = load_chunks([os.path.join(d, "t1") for d in dirs])
    keep = L.turn_records(r1)
    r1_kept = r1[keep]

    # Build canonical board-state byte keys
    n_max = r1_kept["active"].shape[1]
    live = np.arange(n_max, dtype=np.uint16)[None, :] < r1_kept["n_active"][:, None]
    a_c = np.where(live, r1_kept["active"], np.uint16(0xFFFF))
    a_c.sort(axis=1)
    s_c = np.where(r1_kept["scalars"] == 0.0, np.float32(0.0), r1_kept["scalars"])
    a_b = np.ascontiguousarray(a_c, dtype="<u2")
    s_b = np.ascontiguousarray(s_c, dtype="<f4")
    amv, smv = memoryview(a_b).cast("B"), memoryview(s_b).cast("B")
    ab, sb = a_b.shape[1] * 2, s_b.shape[1] * 4
    keys = [bytes(amv[i * ab : (i + 1) * ab]) + bytes(smv[i * sb : (i + 1) * sb]) for i in range(len(r1_kept))]

    # Legacy hash_holdout_mask overlap
    t1_dc = L._t1_dir_counts(dirs)
    old_ho = L.hash_holdout_mask(t1_dc, 20)[keep]
    old_tr_set = {k for k, m in zip(keys, old_ho) if not m}
    old_ho_keys = [k for k, m in zip(keys, old_ho) if m]
    old_leak = sum(1 for k in old_ho_keys if k in old_tr_set)
    old_leak_pct = 100.0 * old_leak / max(len(old_ho_keys), 1)

    # New board_state_holdout_mask overlap
    t0 = time.perf_counter()
    new_ho = L.board_state_holdout_mask(r1_kept["active"], r1_kept["n_active"], r1_kept["scalars"], 20)
    dt = time.perf_counter() - t0
    new_tr_set = {k for k, m in zip(keys, new_ho) if not m}
    new_ho_keys = [k for k, m in zip(keys, new_ho) if m]
    new_leak = sum(1 for k in new_ho_keys if k in new_tr_set)
    new_ho_frac = float(new_ho.mean())

    assert new_leak == 0, f"Expected 0 exact overlap, got {new_leak}"
    assert 0.03 <= new_ho_frac <= 0.08, f"Unexpected holdout fraction: {new_ho_frac:.4f}"

    # Verify T2 and T1E on gen430 too (0.00% root-board overlap & cross-stream consistency)
    r2, _ = L.load_t2([GEN430_DATA])
    ho2 = L.board_state_holdout_mask(r2["ract"], r2["rn"], r2["rscal"], 20)
    es, _, _ = L.ESet.from_dirs([GEN430_DATA], "cpu", min_visits=600)
    e_act, e_cnt, e_scal = es.root_board_state_cpu()
    hoe = L.board_state_holdout_mask(e_act, e_cnt, e_scal, 20)
    assert 0.02 <= float(ho2.mean()) <= 0.09, f"T2 holdout frac out of range: {ho2.mean():.4f}"
    assert 0.02 <= float(hoe.mean()) <= 0.09, f"T1E holdout frac out of range: {hoe.mean():.4f}"

    print(
        f"[PASS] test_board_state_holdout_gen419_430: T1 overlap {old_leak}/{len(old_ho_keys)} ({old_leak_pct:.2f}%) -> "
        f"{new_leak}/{len(new_ho_keys)} (0.00%), holdout={new_ho.sum()}/{len(r1_kept)} ({100*new_ho_frac:.2f}%) in {dt:.3f}s; "
        f"gen430 T2={ho2.sum()}/{len(r2)} ({100*ho2.mean():.2f}%), T1E={hoe.sum()}/{es.n} ({100*hoe.mean():.2f}%)"
    )


def test_opt_init_no_decay_and_schedules():
    """Verify --adam-no-decay-1d grouping, opt.pt save/reload, mismatch resets (incl. Surgery A), and warm schedules."""
    torch.manual_seed(0)
    net1 = L.build_t1("pos:16x1")
    t2 = L.T2Net(16, 16, 1, lview=True, energy_arch="conv3x3_pool")
    main_named = [(f"t2.{n}", p) for n, p in t2.named_parameters()] + [(f"net1.{n}", p) for n, p in net1.named_parameters()]

    # 1) --adam-no-decay-1d param splitting
    groups, g_names, g_shapes, clip_lists = L._build_opt_groups([("main", main_named, 1.5e-4)], wd=1e-4, no_decay_1d=True)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 1e-4 and all(p.ndim >= 2 for p in groups[0]["params"])
    assert groups[1]["weight_decay"] == 0.0 and all(p.ndim < 2 for p in groups[1]["params"])
    assert len(groups[0]["params"]) + len(groups[1]["params"]) == len(main_named)
    assert len(clip_lists) == 1 and len(clip_lists[0]) == len(main_named)

    # 2) Run 3 steps with OneCycleLR -> save opt.pt -> reload into fresh opt
    opt1 = torch.optim.AdamW(groups, lr=1.5e-4, weight_decay=1e-4)
    sched1, sname1, _ = L._build_scheduler(opt1, groups, 3, opt_warm_loaded=False, opt_init_requested=False, warm_schedule="cosine")
    assert sname1 == "onecycle_0.05"
    for _ in range(3):
        opt1.zero_grad()
        loss = sum(p.pow(2).mean() for p in clip_lists[0])
        loss.backward()
        opt1.step()
        sched1.step()

    bn_crc = L._bn_stats_crc(net1, t2)
    compat = L._opt_compat_dict(g_names, g_shapes, 1.5e-4, 1e-4, True, True, (1.0, 1.0, 1.0, 1.0), False, False, bn_crc)

    with tempfile.TemporaryDirectory() as td:
        opt_path = os.path.join(td, "opt.pt")
        torch.save({"compat": compat, "state_dict": opt1.state_dict()}, opt_path)

        # 2a) Exact match warm reload (build fresh param groups as a new gen process does)
        groups2, _, _, _ = L._build_opt_groups([("main", main_named, 1.5e-4)], wd=1e-4, no_decay_1d=True)
        opt2 = torch.optim.AdamW(groups2, lr=1.5e-4, weight_decay=1e-4)
        loaded, msg = L._try_load_opt_init(opt2, opt_path, compat, "cpu")
        assert loaded, msg
        assert "[opt-init] loaded warm AdamW state" in msg
        # Verify stale OneCycleLR lr (~6e-10) was cleaned back to 1.5e-4 before scheduler creation
        assert abs(opt2.param_groups[0]["lr"] - 1.5e-4) < 1e-12
        assert "initial_lr" not in opt2.param_groups[0]
        # Verify AdamW state (step == 3, non-zero exp_avg_sq) survived
        st0 = next(iter(opt2.state.values()))
        assert float(st0["step"]) == 3.0 and float(st0["exp_avg_sq"].abs().sum()) > 0.0

        # Verify warm_cosine schedule across 133 steps: smooth 0.50 -> 0.70 -> 0.30 * lr, mean_lr ~ 7.72e-5
        sched_w, sname_w, mean_lr_w = L._build_scheduler(opt2, groups2, 133, opt_warm_loaded=True, opt_init_requested=True, warm_schedule="cosine")
        assert sname_w == "warm_cosine"
        lrs = []
        for _ in range(133):
            lrs.append(opt2.param_groups[0]["lr"])
            sched_w.step()
        assert abs(lrs[0] - 0.50 * 1.5e-4) < 1e-10, lrs[0]
        assert abs(max(lrs) - 0.70 * 1.5e-4) < 1e-7, max(lrs)
        assert abs(lrs[-1] - 0.30 * 1.5e-4) < 1e-10, lrs[-1]
        assert 7.0e-5 <= (sum(lrs) / len(lrs)) <= 8.2e-5, sum(lrs) / len(lrs)
        assert abs(mean_lr_w - sum(lrs) / len(lrs)) < 1e-10

        # Verify warm_constant schedule: flat 0.50 * lr = 7.5e-5
        groups2c, _, _, _ = L._build_opt_groups([("main", main_named, 1.5e-4)], wd=1e-4, no_decay_1d=True)
        opt2c = torch.optim.AdamW(groups2c, lr=1.5e-4, weight_decay=1e-4)
        L._try_load_opt_init(opt2c, opt_path, compat, "cpu")
        sched_c, sname_c, mean_lr_c = L._build_scheduler(opt2c, groups2c, 133, opt_warm_loaded=True, opt_init_requested=True, warm_schedule="constant")
        assert sname_c == "warm_constant" and abs(mean_lr_c - 7.5e-5) < 1e-12
        assert abs(opt2c.param_groups[0]["lr"] - 7.5e-5) < 1e-12

        # 2b) Mismatch tests -> NEVER crash, always return (False, "[opt-init] mismatch/reset ...")
        # Missing file
        ok, m = L._try_load_opt_init(opt2, os.path.join(td, "missing.pt"), compat, "cpu")
        assert (not ok) and "[opt-init] mismatch/reset" in m
        # Changed stage weights
        c_sw = dict(compat, stage_weights=[1.5, 1.5, 0.6])
        ok, m = L._try_load_opt_init(opt2, opt_path, c_sw, "cpu")
        assert (not ok) and "stage_weights" in m
        # Changed no_decay_1d
        c_nd = dict(compat, no_decay_1d=False)
        ok, m = L._try_load_opt_init(opt2, opt_path, c_nd, "cpu")
        assert (not ok) and "no_decay_1d" in m
        # Simulated Surgery A BN refold (mutating running_var changes bn_stats_crc!)
        for mod in net1.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.running_var.fill_(1.0)
                mod.running_mean.fill_(0.0)
                break
        bn_crc_after = L._bn_stats_crc(net1, t2)
        if bn_crc_after == bn_crc:
            # Initial BN stats were already 0/1; perturb to simulate trained->refolded change
            for mod in net1.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.running_var.fill_(2.5)
                    break
            bn_crc_after = L._bn_stats_crc(net1, t2)
        assert bn_crc_after != bn_crc
        c_surg = dict(compat, bn_stats_crc=bn_crc_after)
        ok, m = L._try_load_opt_init(opt2, opt_path, c_surg, "cpu")
        assert (not ok) and "bn_stats_crc" in m
        # Cold reset uses gentle OneCycleLR(pct_start=0.20)
        groups_r, _, _, _ = L._build_opt_groups([("main", main_named, 1.5e-4)], wd=1e-4, no_decay_1d=True)
        opt_r = torch.optim.AdamW(groups_r, lr=1.5e-4, weight_decay=1e-4)
        sched_r, sname_r, _ = L._build_scheduler(opt_r, groups_r, 133, opt_warm_loaded=False, opt_init_requested=True, warm_schedule="cosine")
        assert sname_r == "cold_onecycle_0.20"
        # Corrupted file
        bad_path = os.path.join(td, "bad.pt")
        with open(bad_path, "wb") as f:
            f.write(b"not a torch file")
        ok, m = L._try_load_opt_init(opt2, bad_path, compat, "cpu")
        assert (not ok) and "[opt-init] mismatch/reset" in m

    print(
        f"[PASS] test_opt_init_no_decay_and_schedules (no_decay_1d split, warm_cosine mean_lr={mean_lr_w:.2e}, "
        f"warm_constant={mean_lr_c:.2e}, Surgery-A/config/missing/corrupt clean resets)"
    )


def test_gen430_two_step_smoke_and_onnx_parity():
    """2-step CPU smoke test on real gen430 data with full Phase 4 flag bundle + warm opt.pt reload + ONNX parity."""
    if not os.path.isdir(GEN430_DATA) or not os.path.isdir(GEN430_NET):
        print("[SKIP] test_gen430_two_step_smoke_and_onnx_parity (gen430 missing)")
        return

    with tempfile.TemporaryDirectory() as td:
        out1 = os.path.join(td, "run1")
        out2 = os.path.join(td, "run2")
        # gen430 has ~11,400 train T2 records -> batch=64, epochs=0.012 gives int(0.012*11400/64) = 2 steps!
        common = [
            sys.executable, LEARNER_PATH,
            "--data", GEN430_DATA,
            "--t1-arch", "pos:128x10",
            "--arch", "48x6",
            "--lview", "--lview-v2", "--gpool", "--gpool-se", "--kid-move-gather", "--t1-node",
            "--t2-per-record-norm", "--t2-stage-weights", "1.0,1.0,1.0",
            "--swa-start", "0.5",
            "--adam-no-decay-1d",
            "--grad-clip", "2.0",
            "--batch", "64",
            "--t1-batch", "256",
            "--energy-weight", "0.2",
            "--energy-arch", "conv3x3_pool",
            "--energy-target", "pairwise_ver",
            "--energy-tau", "0.05",
            "--energy-min-group-visits", "600",
            "--energy-chunk-kids", "4096",
            "--energy-batch", "32",
            "--energy-strat-top", "32",
            "--energy-pair-rel",
            "--energy-within-fate-weight", "0.3",
            "--energy-within-fate-dq", "0.006",
            "--energy-detach",
            "--value-loss", "mse",
            "--freeze-bn",
            "--hash-holdout",
            "--holdout-every", "200",
            "--holdout-energy-max", "16",
            "--skip-holdout-before",
            "--no-steps-export-onnx",
            "--amp", "off",
            "--lr", "1.5e-4",
            "--epochs", "0.011",
            "--seed", "431",
        ]

        # Run 1: cold start from gen430 -> saves net.pt, t2.pt, opt.pt, tier1.onnx, tier2.onnx
        cmd1 = common + ["--t1", os.path.join(GEN430_NET, "net.pt"), "--init", os.path.join(GEN430_NET, "t2.pt"), "--out", out1]
        t0 = time.perf_counter()
        p1 = subprocess.run(cmd1, env=_cpu_env(), capture_output=True, text=True, check=False)
        dt1 = time.perf_counter() - t0
        assert p1.returncode == 0, f"Run 1 failed ({p1.returncode}):\nSTDOUT:\n{p1.stdout[-2000:]}\nSTDERR:\n{p1.stderr[-2000:]}"
        for fn in ("net.pt", "t2.pt", "opt.pt", "tier1.onnx", "tier2.onnx", "meta.json"):
            assert os.path.isfile(os.path.join(out1, fn)), f"Missing {fn} in {out1}"
        m1 = json.load(open(os.path.join(out1, "meta.json")))
        assert m1["steps"] == 2, f"Expected 2 steps, got {m1['steps']}"
        assert m1.get("adam_no_decay_1d") is True
        assert m1.get("swa_start") == 0.5
        assert m1.get("t2_per_record_norm") is True
        assert m1.get("t2_stage_weights") == [1.0, 1.0, 1.0]
        assert m1.get("grad_norm_mean", 0.0) > 0.0 and math.isfinite(m1["grad_norm_mean"])
        assert m1.get("grad_norm_max", 0.0) >= m1["grad_norm_mean"]
        assert "swa: swapped uniform average of last 1/2 steps" in p1.stdout
        assert "grad_norm: mean=" in p1.stdout

        # Run 2: warm reload from run1/{net.pt,t2.pt,opt.pt}
        cmd2 = common + [
            "--t1", os.path.join(out1, "net.pt"),
            "--init", os.path.join(out1, "t2.pt"),
            "--opt-init", os.path.join(out1, "opt.pt"),
            "--out", out2,
        ]
        t0 = time.perf_counter()
        p2 = subprocess.run(cmd2, env=_cpu_env(), capture_output=True, text=True, check=False)
        dt2 = time.perf_counter() - t0
        assert p2.returncode == 0, f"Run 2 failed ({p2.returncode}):\nSTDOUT:\n{p2.stdout[-2000:]}\nSTDERR:\n{p2.stderr[-2000:]}"
        m2 = json.load(open(os.path.join(out2, "meta.json")))
        assert m2.get("opt_warm_loaded") is True, f"Warm opt reload did not activate:\n{p2.stdout}"
        assert m2.get("opt_schedule") == "warm_cosine"
        assert "[opt-init] loaded warm AdamW state" in p2.stdout
        assert m2.get("grad_norm_mean", 0.0) > 0.0 and math.isfinite(m2["grad_norm_mean"])

        # ONNX export parity check on run2/{tier1.onnx,tier2.onnx} vs PyTorch!
        import onnxruntime as ort
        import minions_steps_learner as _sl
        saved_sl = (_sl.NORM, _sl.GPOOL, _sl.GPOOL_SE)
        try:
            _sl.NORM = "bn"
            _sl.GPOOL = True
            _sl.GPOOL_SE = True
            net1 = L.build_t1("pos:128x10").eval()
            net1.load_state_dict(torch.load(os.path.join(out2, "net.pt"), map_location="cpu"))
            trunk = L.Trunk(net1, update_unused_head_bn=True).eval()
            t2 = L.T2Net(128, 48, 6, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True).eval()
            t2.load_state_dict(torch.load(os.path.join(out2, "t2.pt"), map_location="cpu"))
        finally:
            _sl.NORM, _sl.GPOOL, _sl.GPOOL_SE = saved_sl

        r2, k2 = L.load_t2([GEN430_DATA])
        r2 = r2[:8]
        ract = torch.from_numpy(r2["ract"].astype(np.int32))
        rn = torch.from_numpy(r2["rn"].astype(np.int32))
        rscal = torch.from_numpy(r2["rscal"].astype(np.float32))
        nact = torch.from_numpy(r2["nact"].astype(np.int32))
        nn_ = torch.from_numpy(r2["nn"].astype(np.int32))
        nscal = torch.from_numpy(r2["nscal"].astype(np.float32))

        r_idx = torch.where(torch.arange(L.MAX_ACTIVE)[None, :] < rn[:, None], ract, L.SPARSE_DIM).to(torch.int32)
        n_idx = torch.where(torch.arange(L.MAX_ACTIVE)[None, :] < nn_[:, None], nact, L.SPARSE_DIM).to(torch.int32)
        h_idx = torch.arange(len(r2), dtype=torch.int32)
        # Build flat kid indices (row * CELLS * LV_SLOTS + cell * LV_SLOTS + slot) from real gen430 kids
        k_cnt = int(r2["kids"].sum())
        k_sub = k2[:k_cnt]
        rec_of = np.repeat(np.arange(len(r2), dtype=np.int64), r2["kids"].astype(np.int64))
        kid_flat = torch.from_numpy(
            (rec_of * (L.CELLS * L.LV_SLOTS) + k_sub["cell"].astype(np.int64) * L.LV_SLOTS + k_sub["slot"].astype(np.int64)).astype(np.int32)
        )

        with torch.no_grad():
            t1_exp = L.Tier1Export(trunk, t2, pos_value=False).eval()
            t2_exp = L.Tier2Export(t2).eval()
            v1_pt, h_pt = t1_exp(r_idx, rscal)
            lg_pt, vl_pt, vn_pt, e_pt = t2_exp(h_pt, h_idx, n_idx, nscal, kid_flat)

        s1 = ort.InferenceSession(os.path.join(out2, "tier1.onnx"), providers=["CPUExecutionProvider"])
        s2 = ort.InferenceSession(os.path.join(out2, "tier2.onnx"), providers=["CPUExecutionProvider"])
        v1_ort, h_ort = s1.run(None, {"ridx": r_idx.numpy(), "rscal": rscal.numpy()})
        lg_ort, vl_ort, vn_ort, e_ort = s2.run(
            None,
            {
                "hs": h_ort,
                "hidx": h_idx.numpy(),
                "nidx": n_idx.numpy(),
                "nscal": nscal.numpy(),
                "kid": kid_flat.numpy(),
            },
        )

        d_h = float(np.abs(h_pt.float().numpy() - h_ort.astype(np.float32)).max())
        d_v1 = float(np.abs(v1_pt.numpy().reshape(-1) - v1_ort.reshape(-1)).max())
        d_lg = float(np.abs(lg_pt.numpy() - lg_ort).max())
        d_vl = float(np.abs(vl_pt.numpy() - vl_ort).max())
        d_vn = float(np.abs(vn_pt.numpy().reshape(-1) - vn_ort.reshape(-1)).max())
        d_e = float(np.abs(e_pt.numpy().reshape(-1) - e_ort.reshape(-1)).max())
        max_fp32_diff = max(d_v1, d_lg, d_vl, d_vn, d_e)
        # h is exported as fp16 (1 ULP at |h|~2..4 is 1.95e-3); all fp32 outputs stay < 2e-4.
        assert d_h < 5e-3 and max_fp32_diff < 2e-4, (
            f"ONNX parity failed: h(fp16)={d_h:.2e} v1={d_v1:.2e} lg={d_lg:.2e} vl={d_vl:.2e} vn={d_vn:.2e} e={d_e:.2e}"
        )

        print(
            f"[PASS] test_gen430_two_step_smoke_and_onnx_parity: run1={dt1:.1f}s (gn={m1['grad_norm_mean']:.3f}/{m1['grad_norm_max']:.3f}), "
            f"run2_warm={dt2:.1f}s (gn={m2['grad_norm_mean']:.3f}/{m2['grad_norm_max']:.3f}), "
            f"onnx_fp32_max_diff={max_fp32_diff:.2e} (h_fp16={d_h:.2e}, v1={d_v1:.1e}, lg={d_lg:.1e}, vl={d_vl:.1e}, vn={d_vn:.1e}, e={d_e:.1e})"
        )


def main():
    test_pairwise_ver_synthetic_parity()
    test_pairwise_ver_gen430_parity_and_speedup()
    test_board_state_holdout_synthetic()
    test_board_state_holdout_gen419_430()
    test_opt_init_no_decay_and_schedules()
    test_gen430_two_step_smoke_and_onnx_parity()
    print("\nALL PHASE 4 PYTHON LEARNER CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
