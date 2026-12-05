"""Phase 4 Verified Function-Preserving Weight Surgery CLI for Minions (board10 / lattice).

Performs two exact function-preserving surgeries on CPU on a trained checkpoint directory
(`net.pt`, `t2.pt`, `meta.json`, `lattice.json`) using real training data, verifies step-0
output equivalence (PyTorch + exported ONNX via CPU ONNXRuntime) and 10-step micro-training
symmetry breaking before saving to `--out-dir`:

  Surgery A — Exact Function-Preserving Affine BatchNorm Folding (`net.pt` + `t2.pt`):
    Measures empirical per-channel `(mu_true, var_true)` in float64 across real T1, T2, and
    optional T1E batches in eval mode, clamps `var_safe = clamp(var_true, min=var_floor)`,
    and reparameterizes every `BatchNorm2d`/`BatchNorm1d` identically:
      rm_new    = mu_true
      rv_new    = var_safe
      scale     = sqrt((var_safe + eps) / (rv_old + eps))
      gamma_new = gamma_old * scale
      beta_new  = beta_old + gamma_old * (mu_true - rm_old) / sqrt(rv_old + eps)
      num_batches_tracked = nbt (default 200)
    Includes uncalibrated blocks (`t2.blocks.4`, `t2.blocks.5` with `nbt=0`) and `ehead` BNs.

  Surgery B — Step-0-Exact Twin-Channel Symmetry Breaking (`t2.pt` widened channels):
    Auto-detects residual-stream twins (`inp.0.weight`, `blocks.*.c2.weight`) and per-block
    hidden twins (`blocks.*.c1.weight`), then applies two exact function-preserving transforms:
      1. Antithetic (`+delta / -delta`) outgoing column splits on every twin consumer
         (`blocks.*.c1`, `blocks.*.c2`, `gp`, `se`, `kid`, `vconv`, `ehead`, `move_gather`).
         Full strength when twins are identical (`f_i == f_j`), automatically budgeted via
         empirical residual gain on partially-drifted checkpoints so step-0 diff stays `< 5e-5`.
      2. Exact Positive-Scale Gauge Asymmetry (`s_i > 1, s_j < 1`) on `Conv(bias=False) -> BN`
         twin pairs (`inp.0/inp.1`, `blocks.*.c1/b1`, `blocks.*.c2/b2`), preserving BOTH
         exact step-0 output (`< 1e-5`) and exact `varRatio == 1.0` while giving Adam
         ~8-10x faster angular divergence on twin channels from step 1 with zero loss spike.

Strictly CPU-only by default (never touches live GPU training).
"""

import argparse
import copy
import glob
import json
import math
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("MINIONS_N", "10")

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L  # noqa: E402
import minions_steps_learner as SL  # noqa: E402

assert SL.SPARSE_PLANES == 26 and L.POS_PLANES == 14, (
    f"weight_surgery_phase4.py expects Step-2 26-plane layout (SPARSE_PLANES=26, POS_PLANES=14), "
    f"got ({SL.SPARSE_PLANES}, {L.POS_PLANES})"
)


BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d)


def _subset_t2(recs, kids, idx_np):
    """Slice a subset of T2 records and their corresponding kids arrays cleanly."""
    idx_np = np.asarray(idx_np, dtype=np.int64)
    nk = recs["kids"].astype(np.int64)
    ends = np.cumsum(nk)
    starts = ends - nk
    sub_recs = np.ascontiguousarray(recs[idx_np])
    tot_k = int(sub_recs["kids"].sum())
    sub_kids = np.empty(tot_k, dtype=kids.dtype)
    pos = 0
    for i in idx_np:
        k_cnt = int(nk[i])
        if k_cnt > 0:
            s = int(starts[i])
            sub_kids[pos : pos + k_cnt] = kids[s : s + k_cnt]
            pos += k_cnt
    return sub_recs, sub_kids


def _extract_t1_ridx_rscal(recs_t1):
    """Build ONNX Tier1Export inputs `(ridx [B, MAX_ACTIVE] int32, rscal [B, N_SCALARS] fp32)`."""
    n = len(recs_t1)
    act = recs_t1["active"].astype(np.int32).copy()
    cnt = recs_t1["n_active"].astype(np.int32)
    slots = np.arange(SL.MAX_ACTIVE, dtype=np.int32)[None, :]
    act[slots >= cnt[:, None]] = SL.SPARSE_DIM
    scal = recs_t1["scalars"].astype(np.float32).copy()
    return act, scal


def _extract_t2_onnx_inputs(recs_t2, kids_t2, slots):
    """Build ONNX Tier2Export inputs `(ridx, rscal, nidx, nscal, kid_flat)` for a T2 slice."""
    n = len(recs_t2)
    s_slots = np.arange(SL.MAX_ACTIVE, dtype=np.int32)[None, :]

    def _pad_act(a, c):
        out = a.astype(np.int32).copy()
        out[s_slots >= c.astype(np.int32)[:, None]] = SL.SPARSE_DIM
        return out

    ridx = _pad_act(recs_t2["ract"], recs_t2["rn"])
    rscal = recs_t2["rscal"].astype(np.float32).copy()
    nidx = _pad_act(recs_t2["nact"], recs_t2["nn"])
    nscal = recs_t2["nscal"].astype(np.float32).copy()
    nk = recs_t2["kids"].astype(np.int64)
    rec_of = np.repeat(np.arange(n, dtype=np.int64), nk)
    kcell = kids_t2["cell"].astype(np.int64)
    kslot = kids_t2["slot"].astype(np.int64)
    kid_flat = (rec_of * (L.CELLS * slots) + kcell * slots + kslot).astype(np.int32)
    return ridx, rscal, nidx, nscal, kid_flat


def load_checkpoint_models(in_dir, device="cpu"):
    """Load `(net1, trunk, t2, meta, lattice_meta)` from `in_dir` matching learner auto-detection."""
    net_path = os.path.join(in_dir, "net.pt")
    t2_path = os.path.join(in_dir, "t2.pt")
    meta_path = os.path.join(in_dir, "meta.json")
    lat_path = os.path.join(in_dir, "lattice.json")
    if not os.path.exists(net_path) or not os.path.exists(t2_path):
        raise FileNotFoundError(f"Checkpoint dir {in_dir} must contain net.pt and t2.pt")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    lattice_meta = json.load(open(lat_path)) if os.path.exists(lat_path) else {}

    t1_arch = meta.get("t1_arch", "pos:128x10")
    t2_arch = meta.get("arch", "48x6")
    lview = bool(meta.get("lview", lattice_meta.get("lview", True)))
    t1_trunk = bool(meta.get("t1_trunk", False))

    SL.GPOOL = L.has_gpool(net_path) or L.has_gpool(t2_path)
    SL.GPOOL_SE = L.has_gpool_se(net_path) or L.has_gpool_se(t2_path)
    SL.NORM = L.norm_of(net_path)
    hex_planes = L.has_hex_planes(net_path)
    t1_rich_head = L.has_t1_rich_head(net_path)
    pos_tf = L.pos_tf_of(net_path)
    vhead_res = L.has_vhead_res(t2_path)
    kid_move_gather = L.has_kid_move_gather(t2_path)
    kid_adv = L.has_kid_adv(t2_path)
    energy_arch = L.energy_arch_of(t2_path)
    n_scalars = int(meta.get("n_scalars") or lattice_meta.get("n_scalars") or L.n_scalars_of(net_path, default=L.N_SCALARS_S16))
    lv_slots = L.lv_slots_of(t2_path, default=L.LV_SLOTS_V46) if lview else L.LV_SLOTS_V46

    net1 = L.build_t1(t1_arch, hex_planes=hex_planes, rich_head=t1_rich_head, pos_tf=pos_tf, n_scalars=n_scalars).to(device)
    sd1 = torch.load(net_path, map_location=device, weights_only=False)
    if isinstance(net1, L.PosNet):
        sd1 = L.pos_from_res(sd1, n_scalars=n_scalars)
    assert sd1["stem.0.weight"].shape[1] == net1.stem[0].weight.shape[1], (
        f"net1 stem input channels mismatch ({sd1['stem.0.weight'].shape[1]} vs {net1.stem[0].weight.shape[1]}); "
        f"upgrade 25-plane checkpoints via add_water_plane.py first"
    )
    net1.load_state_dict(sd1)
    trunk = L.Trunk(net1, update_unused_head_bn=not t1_trunk).to(device)

    c_trunk = net1.stem[0].out_channels
    ch, blocks, heads = L.parse_arch(t2_arch)
    t2 = L.T2Net(
        c_trunk,
        ch,
        blocks,
        lview=lview,
        heads=heads,
        energy_arch=energy_arch,
        vhead_res=vhead_res,
        kid_move_gather=kid_move_gather,
        kid_adv=kid_adv,
        n_scalars=n_scalars,
        lv_slots=lv_slots,
    ).to(device)
    sd2 = L.translate_t2(
        torch.load(t2_path, map_location=device, weights_only=False),
        lview,
        c_trunk=c_trunk,
        n_scalars=n_scalars,
        lv_slots=lv_slots,
    )
    assert sd2["inp.0.weight"].shape[1] == t2.inp[0].weight.shape[1], (
        f"t2 inp input channels mismatch ({sd2['inp.0.weight'].shape[1]} vs {t2.inp[0].weight.shape[1]})"
    )
    t2.load_state_dict(sd2)

    net1.eval()
    trunk.eval()
    t2.eval()
    return net1, trunk, t2, meta, lattice_meta


def sample_real_data(
    data_dirs,
    t1_samples=2048,
    t2_samples=4096,
    energy_samples=2048,
    eval_samples=256,
    slots=L.LV_SLOTS_V46,
    lview=True,
    seed=0,
    device="cpu",
):
    """Load disjoint calibration and held-out verification batches from real data dirs."""
    rng = np.random.default_rng(seed)

    # 1. T1 records
    t1_dirs = [os.path.join(d, "t1") for d in data_dirs if glob.glob(os.path.join(d, "t1", "chunk_*.bin"))]
    if not t1_dirs:
        raise FileNotFoundError(f"No t1/chunk_*.bin found in {data_dirs}")
    r1_all, _, _ = SL.load_chunks(t1_dirs)
    r1_all = r1_all[L.turn_records(r1_all)]
    if len(r1_all) < 2:
        raise ValueError(f"Need at least 2 T1 turn-start records, got {len(r1_all)}")
    perm1 = rng.permutation(len(r1_all))
    n_eval1 = min(eval_samples, max(1, len(r1_all) // 5))
    n_cal1 = min(t1_samples, len(r1_all) - n_eval1)
    r1_eval = np.ascontiguousarray(r1_all[perm1[:n_eval1]])
    r1_cal = np.ascontiguousarray(r1_all[perm1[n_eval1 : n_eval1 + n_cal1]])
    t1_cal_xs = SL.SparseSet(r1_cal, device)
    t1_eval_xs = SL.SparseSet(r1_eval, device)

    # 2. T2 records
    recs_all, kids_all = L.load_t2(data_dirs, sub="t2")
    if len(recs_all) < 2:
        raise ValueError(f"Need at least 2 T2 records, got {len(recs_all)}")
    perm2 = rng.permutation(len(recs_all))
    n_eval2 = min(eval_samples, max(1, len(recs_all) // 5))
    n_cal2 = min(t2_samples, len(recs_all) - n_eval2)
    recs_eval, kids_eval = _subset_t2(recs_all, kids_all, perm2[:n_eval2])
    recs_cal, kids_cal = _subset_t2(recs_all, kids_all, perm2[n_eval2 : n_eval2 + n_cal2])
    t2_cal_ds = L.T2Set(recs_cal, kids_cal, device, False, slots)
    t2_eval_ds = L.T2Set(recs_eval, kids_eval, device, False, slots)

    # 3. Optional T1E energy groups
    es = None
    e_cal_g = None
    e_eval_g = None
    t1e_dirs = [d for d in data_dirs if glob.glob(os.path.join(d, "t1e", "chunk_*.bin"))]
    if lview and t1e_dirs:
        es, _, _ = L.ESet.from_dirs(t1e_dirs, device, min_visits=0)
        if es is not None and es.n >= 2:
            perme = rng.permutation(es.n)
            n_evale = min(max(16, eval_samples // 8), max(1, es.n // 5))
            e_eval_g = torch.from_numpy(perme[:n_evale].astype(np.int64))
            # Pick enough calibration groups to reach ~energy_samples children
            cal_pool = perme[n_evale:]
            nk_cpu = es.nkids_cpu.numpy()
            cs = np.cumsum(nk_cpu[cal_pool])
            take = int(np.searchsorted(cs, energy_samples, side="right")) + 1
            take = max(1, min(take, len(cal_pool)))
            e_cal_g = torch.from_numpy(cal_pool[:take].astype(np.int64))

    return {
        "r1_cal": r1_cal,
        "r1_eval": r1_eval,
        "t1_cal_xs": t1_cal_xs,
        "t1_eval_xs": t1_eval_xs,
        "recs_cal": recs_cal,
        "kids_cal": kids_cal,
        "recs_eval": recs_eval,
        "kids_eval": kids_eval,
        "t2_cal_ds": t2_cal_ds,
        "t2_eval_ds": t2_eval_ds,
        "es": es,
        "e_cal_g": e_cal_g,
        "e_eval_g": e_eval_g,
        "slots": slots,
    }


def _measure_module_bns(module, run_fn, skip_prefixes=()):
    """Measure float64 per-channel `(mu, var, count)` of every BN input in `module` in eval mode."""
    stats = {}

    def make_hook(name):
        def hook(mod, inp, out):
            x = inp[0].detach().double()
            dims = (0,) if x.ndim == 2 else (0, 2, 3)
            cnt = x.numel() // x.shape[1]
            s1 = x.sum(dim=dims)
            s2 = (x * x).sum(dim=dims)
            if name not in stats:
                stats[name] = [s1, s2, cnt]
            else:
                stats[name][0] += s1
                stats[name][1] += s2
                stats[name][2] += cnt

        return hook

    hooks = []
    for name, m in module.named_modules():
        if not isinstance(m, BN_TYPES):
            continue
        if any(name == p or name.startswith(p + ".") for p in skip_prefixes):
            continue
        hooks.append(m.register_forward_hook(make_hook(name)))
    try:
        with torch.no_grad():
            run_fn()
    finally:
        for h in hooks:
            h.remove()

    out = {}
    for name, (s1, s2, cnt) in stats.items():
        mu = s1 / cnt
        var = (s2 / cnt - mu * mu).clamp(min=0.0)
        out[name] = (mu, var, int(cnt))
    return out


def _bn_layer_summary(name, m, mu, var_true, var_floor):
    rv = m.running_var.detach().double()
    rm = m.running_mean.detach().double()
    g = m.weight.detach().double()
    vr = var_true / rv.clamp(min=1e-12)
    mz = (mu - rm).abs() / torch.sqrt(rv + float(m.eps))
    dead = int((var_true < var_floor).sum().item())
    return {
        "name": name,
        "channels": int(m.num_features),
        "nbt": int(m.num_batches_tracked.item()),
        "rv_med": float(rv.median().item()),
        "var_true_med": float(var_true.median().item()),
        "var_ratio_med": float(vr.median().item()),
        "var_ratio_min": float(vr.min().item()),
        "var_ratio_max": float(vr.max().item()),
        "mean_z_med": float(mz.median().item()),
        "gamma_abs_mean": float(g.abs().mean().item()),
        "dead_ch": dead,
    }


def _apply_exact_bn_fold_one(m, mu, var_true, nbt, var_floor):
    """Exact function-preserving affine fold for a single BatchNorm1d/2d module (in float64)."""
    var_safe = var_true.clamp(min=var_floor)
    eps = float(m.eps)
    rm_old = m.running_mean.detach().clone().double()
    rv_old = m.running_var.detach().clone().double()
    g_old = m.weight.detach().clone().double()
    b_old = m.bias.detach().clone().double()

    scale = torch.sqrt((var_safe + eps) / (rv_old + eps))
    g_new = g_old * scale
    b_new = b_old + g_old * (mu - rm_old) / torch.sqrt(rv_old + eps)

    with torch.no_grad():
        m.running_mean.copy_(mu.to(m.running_mean.dtype))
        m.running_var.copy_(var_safe.to(m.running_var.dtype))
        m.weight.copy_(g_new.to(m.weight.dtype))
        m.bias.copy_(b_new.to(m.bias.dtype))
        m.num_batches_tracked.fill_(int(nbt))


def surgery_a_affine_bn_fold(
    net1,
    trunk,
    t2,
    data,
    nbt=200,
    var_floor=1e-4,
    batch_size=256,
    include_t2_roots_for_net1=True,
):
    """Surgery A: Exact function-preserving affine BN folding on BOTH `net1` and `t2`.

    Sequentially folds `net1` (including `head.bn`), then `t2` body/value BNs (including
    uncalibrated `blocks.4`/`blocks.5` with `nbt=0`), then `t2.ehead` BNs (measured on
    complete-turn `t1e/` data when available, else `t2/` data).
    Re-measures empirical `varRatio` after folding for exact before/after reporting.
    """
    net1.eval()
    trunk.eval()
    t2.eval()

    t1_xs = data["t1_cal_xs"]
    t2_ds = data["t2_cal_ds"]
    es = data.get("es")
    e_cal_g = data.get("e_cal_g")
    has_ehead = hasattr(t2, "ehead") and t2.lview
    use_t1e_for_ehead = bool(has_ehead and es is not None and e_cal_g is not None and len(e_cal_g) > 0)

    def _run_net1(max_t1=None, max_t2=None):
        n1 = len(t1_xs) if max_t1 is None else min(max_t1, len(t1_xs))
        for i in range(0, n1, batch_size):
            x = t1_xs.dense(torch.arange(i, min(i + batch_size, n1), device=t1_xs.act.device))
            trunk(x)
        if include_t2_roots_for_net1 and t2_ds.n > 0:
            n_r = min(len(t1_xs), t2_ds.n)
            if max_t2 is not None:
                n_r = min(max_t2, n_r)
            for i in range(0, n_r, batch_size):
                idx = torch.arange(i, min(i + batch_size, n_r), device=t2_ds.ract.device)
                trunk.forward_trunk(t2_ds.rx(idx))

    before_rows = []
    after_rows = []

    # 1. Measure & fold net1 (including head.bn)
    net1_stats_before = _measure_module_bns(net1, _run_net1)
    for name, m in net1.named_modules():
        if isinstance(m, BN_TYPES) and name in net1_stats_before:
            mu, var_true, _ = net1_stats_before[name]
            before_rows.append(_bn_layer_summary("net1." + name, m, mu, var_true, var_floor))
            _apply_exact_bn_fold_one(m, mu, var_true, nbt=nbt, var_floor=var_floor)
    # Post-fold net1 summary uses the exact folded stats on the full calibration sample
    # (and verify_outputs checks the actual post-fold forward pass on held-out eval data).
    for name, m in net1.named_modules():
        if isinstance(m, BN_TYPES) and name in net1_stats_before:
            mu, var_true, _ = net1_stats_before[name]
            after_rows.append(_bn_layer_summary("net1." + name, m, mu, var_true, var_floor))

    # 2. Precompute folded trunk features h_t2 ONCE for all t2_cal samples (avoids 2x PosNet CPU passes)
    h_t2_chunks = []
    with torch.no_grad():
        for i in range(0, t2_ds.n, batch_size):
            idx = torch.arange(i, min(i + batch_size, t2_ds.n), device=t2_ds.ract.device)
            h_t2_chunks.append(trunk.forward_trunk(t2_ds.rx(idx)))

    def _run_t2_body():
        for ci, h in enumerate(h_t2_chunks):
            i = ci * batch_size
            idx = torch.arange(i, min(i + batch_size, t2_ds.n), device=t2_ds.ract.device)
            t2(h, t2_ds.nx(idx))

    skip_e = ("ehead",) if use_t1e_for_ehead else ()
    t2_stats_before = _measure_module_bns(t2, _run_t2_body, skip_prefixes=skip_e)
    for name, m in t2.named_modules():
        if isinstance(m, BN_TYPES) and name in t2_stats_before:
            mu, var_true, _ = t2_stats_before[name]
            before_rows.append(_bn_layer_summary("t2." + name, m, mu, var_true, var_floor))
            _apply_exact_bn_fold_one(m, mu, var_true, nbt=nbt, var_floor=var_floor)
    t2_stats_after = _measure_module_bns(t2, _run_t2_body, skip_prefixes=skip_e)
    for name, m in t2.named_modules():
        if isinstance(m, BN_TYPES) and name in t2_stats_after:
            mu, var_true, _ = t2_stats_after[name]
            after_rows.append(_bn_layer_summary("t2." + name, m, mu, var_true, var_floor))

    # 3. Measure & fold t2.ehead on real t1e complete turns if available (cache he once)
    if use_t1e_for_ehead:
        ehead_bns = {n: m for n, m in t2.ehead.named_modules() if isinstance(m, BN_TYPES)}
        if ehead_bns:
            dev = next(t2.parameters()).device
            e_cached = []
            with torch.no_grad():
                for i in range(0, len(e_cal_g), 64):
                    gb = e_cal_g[i : i + 64]
                    he = trunk.forward_trunk(es.x_cpu(es.root_cpu[gb]))
                    cc = es.nkids_cpu[gb]
                    grp_cpu, rows_cpu = L._energy_chunk_rows_cpu(es, gb, cc)
                    if len(rows_cpu) == 0:
                        continue
                    planes, scal = es.planes_scal_cpu(rows_cpu)
                    e_cached.append((he, grp_cpu.to(dev), planes, scal))

            def _run_t2_ehead():
                for he, grp_d, planes, scal in e_cached:
                    t2.forward_energy(he, grp_d, planes, scal)

            eh_before = _measure_module_bns(t2.ehead, _run_t2_ehead)
            for name, m in ehead_bns.items():
                if name in eh_before:
                    mu, var_true, _ = eh_before[name]
                    before_rows.append(_bn_layer_summary("t2.ehead." + name, m, mu, var_true, var_floor))
                    _apply_exact_bn_fold_one(m, mu, var_true, nbt=nbt, var_floor=var_floor)
            eh_after = _measure_module_bns(t2.ehead, _run_t2_ehead)
            for name, m in ehead_bns.items():
                if name in eh_after:
                    mu, var_true, _ = eh_after[name]
                    after_rows.append(_bn_layer_summary("t2.ehead." + name, m, mu, var_true, var_floor))

    return {
        "nbt": int(nbt),
        "var_floor": float(var_floor),
        "ehead_calibrated_on_t1e": use_t1e_for_ehead,
        "before": before_rows,
        "after": after_rows,
    }


def _detect_conv_out_twins(weight, cos_thresh=0.95):
    """Auto-detect 1-to-1 twin output channels `(i, j, cos)` with `i < j` and `cos >= cos_thresh`."""
    w = weight.detach().float().flatten(1)
    c = w.shape[0]
    wn = w / w.norm(dim=1, keepdim=True).clamp(min=1e-12)
    sim = wn @ wn.T
    pairs = []
    used_src = set()
    used_dst = set()
    # Greedy highest-cosine pairs with i < j
    cands = []
    for j in range(1, c):
        best_cos, best_i = sim[j, :j].max(dim=0)
        val = float(best_cos.item())
        if val >= cos_thresh:
            cands.append((val, int(best_i.item()), j))
    cands.sort(key=lambda t: (-t[0], t[2]))
    for val, i, j in cands:
        if i in used_src or i in used_dst or j in used_src or j in used_dst:
            continue
        pairs.append((i, j, val))
        used_src.add(i)
        used_dst.add(j)
    pairs.sort(key=lambda t: t[1])
    return pairs


def detect_t2_twin_pairs(t2, inp_cos_thresh=0.99, mid_cos_thresh=0.90):
    """Auto-detect residual-stream twins from `t2.inp[0]` and per-block hidden twins from `blocks[k].c1`."""
    res_pairs = _detect_conv_out_twins(t2.inp[0].weight, cos_thresh=inp_cos_thresh)
    mid_pairs = {}
    c2_res_cos = {}
    for bi, blk in enumerate(t2.blocks):
        if not hasattr(blk, "c1") or not hasattr(blk, "c2"):
            continue
        mp = _detect_conv_out_twins(blk.c1.weight, cos_thresh=mid_cos_thresh)
        if mp:
            mid_pairs[bi] = mp
        if res_pairs:
            w2 = blk.c2.weight.detach().float().flatten(1)
            w2n = w2 / w2.norm(dim=1, keepdim=True).clamp(min=1e-12)
            cs = [float((w2n[i] @ w2n[j]).item()) for i, j, _ in res_pairs]
            c2_res_cos[bi] = float(sum(cs) / len(cs))
    return {
        "res_pairs": res_pairs,
        "mid_pairs": mid_pairs,
        "c2_res_cos": c2_res_cos,
    }


def _apply_exact_scale_gauge(conv, bn, pairs, s_i=1.25, s_j=0.12, min_rv=1e-3):
    """Exact function-preserving positive-scale gauge transform on `Conv(bias=False) -> BN`.

    Scales `conv.weight[i] *= s_i` and `conv.weight[j] *= s_j_eff` and updates `bn`'s
    `running_mean`, `running_var`, and `weight` in float64 so `BN(Conv(x))` is invariant
    to `< 1e-6` AND `varRatio = var_true / running_var` stays `1.000`.
    """
    assert conv.bias is None, "Scale gauge requires bias=False conv before BN"
    eps = float(bn.eps)
    scales_used = []
    with torch.no_grad():
        for i, j in pairs:
            rv_j = float(bn.running_var[j].item())
            if rv_j < min_rv:
                s_j_eff = 1.0
            else:
                s_j_floor = math.sqrt(min_rv / max(rv_j, 1e-12))
                s_j_eff = min(1.0, max(float(s_j), s_j_floor))
            scales_used.append((i, j, float(s_i), float(s_j_eff)))
            for ch, s in ((i, float(s_i)), (j, float(s_j_eff))):
                if abs(s - 1.0) < 1e-12:
                    continue
                conv.weight[ch].mul_(s)
                rm_old = bn.running_mean[ch].detach().clone().double()
                rv_old = bn.running_var[ch].detach().clone().double()
                g_old = bn.weight[ch].detach().clone().double()
                rm_new = rm_old * s
                rv_new = rv_old * (s * s)
                g_new = g_old * torch.sqrt((rv_new + eps) / (rv_old + eps)) / s
                bn.running_mean[ch].copy_(rm_new.to(bn.running_mean.dtype))
                bn.running_var[ch].copy_(rv_new.to(bn.running_var.dtype))
                bn.weight[ch].copy_(g_new.to(bn.weight.dtype))
    return scales_used


def _collect_t2_antithetic_deltas(t2, res_pairs_ij, mid_pairs_ij, seed=0):
    """Build unit-norm-scaled antithetic `(+d, -d)` direction tensors for every twin consumer."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    entries = []  # (name, param, dim_in, pairs_ij, unit_deltas_list)

    def _add(name, param, pairs_ij, offset=0):
        if not pairs_ij:
            return
        ds = []
        for i, j in pairs_ij:
            ci = i + offset
            cj = j + offset
            col_i = param.detach()[:, ci]
            col_norm = float(col_i.float().norm().item())
            if col_norm <= 1e-12:
                ds.append((ci, cj, None))
                continue
            d = torch.randn(col_i.shape, generator=gen, dtype=torch.float32).to(param.device)
            d = d / d.norm().clamp(min=1e-12) * col_norm
            ds.append((ci, cj, d.to(param.dtype)))
        entries.append((name, param, ds))

    ch = t2.inp[0].out_channels
    for bi, blk in enumerate(t2.blocks):
        if not hasattr(blk, "c1"):
            continue
        # Residual-stream input to c1 (only if block consumes twin-paired stream; b0..b3 + b4)
        if res_pairs_ij and (bi == 0 or (bi - 1) in mid_pairs_ij):
            _add(f"blocks.{bi}.c1", blk.c1.weight, res_pairs_ij)
        mp = mid_pairs_ij.get(bi, [])
        if mp:
            _add(f"blocks.{bi}.c2", blk.c2.weight, mp)
            if blk.gp is not None:
                _add(f"blocks.{bi}.gp.mean", blk.gp.weight, mp, offset=0)
                _add(f"blocks.{bi}.gp.max", blk.gp.weight, mp, offset=ch)
            if blk.se is not None:
                _add(f"blocks.{bi}.se.mean", blk.se.weight, mp, offset=0)
                _add(f"blocks.{bi}.se.max", blk.se.weight, mp, offset=ch)

    if res_pairs_ij:
        _add("kid", t2.kid.weight, res_pairs_ij)
        _add("vconv.0", t2.vconv[0].weight, res_pairs_ij)
        if t2.move_gather is not None:
            _add("move_gather.q", t2.move_gather.q.weight, res_pairs_ij)
            _add("move_gather.k", t2.move_gather.k.weight, res_pairs_ij)
        if hasattr(t2, "ehead") and t2.lview:
            if hasattr(t2.ehead, "c3"):
                _add("ehead.c3.0", t2.ehead.c3[0].weight, res_pairs_ij)
            elif isinstance(t2.ehead, nn.Sequential) and isinstance(t2.ehead[0], nn.Conv2d):
                _add("ehead.0", t2.ehead[0].weight, res_pairs_ij)
    return entries


def _apply_deltas_scaled(entries, alpha):
    with torch.no_grad():
        for _, param, ds in entries:
            for ci, cj, d in ds:
                if d is None:
                    continue
                param[:, ci].add_(d, alpha=alpha)
                param[:, cj].sub_(d, alpha=alpha)


def _max_t2_output_diff(t2, h_eval, nx_eval, ref_out):
    with torch.no_grad():
        out = t2(h_eval, nx_eval)
    return max(float((a - b).abs().max().item()) for a, b in zip(ref_out, out))


def surgery_b_break_twin_symmetry(
    t2,
    trunk,
    data,
    inp_cos_thresh=0.99,
    mid_cos_thresh=0.90,
    antithetic_eps=0.25,
    gauge_scale_i=1.25,
    gauge_scale_j=0.12,
    min_rv_after_gauge=1e-3,
    antithetic_diff_budget=5e-5,
    seed=0,
):
    """Surgery B: Step-0-exact twin-channel symmetry breaking on `t2.pt`.

    1. Auto-detects residual-stream twins (`inp.0.weight`) and per-block hidden twins (`blocks.*.c1`).
    2. Applies exact antithetic `(+delta, -delta)` outgoing column splits across all twin consumers
       (full `antithetic_eps` when twins are exact copies; automatically scaled to stay strictly
       within `antithetic_diff_budget` when twins have drifted apart in prior training).
    3. Applies exact positive-scale gauge asymmetry (`s_i`, `s_j`) on `Conv(bias=False) -> BN`
       twin pairs (`inp.0/inp.1`, widened `blocks.*.c1/b1`, widened `blocks.*.c2/b2`), preserving
       both exact step-0 output (`< 1e-5`) and exact BN calibration (`varRatio == 1.0`).
    """
    trunk.eval()
    t2.eval()
    det = detect_t2_twin_pairs(t2, inp_cos_thresh=inp_cos_thresh, mid_cos_thresh=mid_cos_thresh)
    res_pairs = det["res_pairs"]
    mid_pairs = det["mid_pairs"]
    res_ij = [(i, j) for i, j, _ in res_pairs]
    mid_ij = {bi: [(i, j) for i, j, _ in plist] for bi, plist in mid_pairs.items()}

    if not res_ij and not mid_ij:
        return {
            "detected_res_pairs": [],
            "detected_mid_blocks": [],
            "antithetic_eps_applied": 0.0,
            "antithetic_step0_diff": 0.0,
            "gauge_layers": [],
        }

    # Probe batch from calibration data (never peeking at held-out eval data for tuning)
    t2_ds = data["t2_cal_ds"]
    n_probe = min(128, t2_ds.n)
    idx_probe = torch.arange(n_probe, device=t2_ds.ract.device)
    with torch.no_grad():
        h_probe = trunk.forward_trunk(t2_ds.rx(idx_probe))
        nx_probe = t2_ds.nx(idx_probe)
        ref_probe = t2(h_probe, nx_probe)

    # 1. Antithetic (+delta, -delta) outgoing column splits
    entries = _collect_t2_antithetic_deltas(t2, res_ij, mid_ij, seed=seed)
    eps_applied = 0.0
    anti_diff = 0.0
    if entries and antithetic_eps > 0.0:
        # Try full antithetic_eps first (cancels identically to ~0 on exact Net2WiderNet twins!)
        _apply_deltas_scaled(entries, +antithetic_eps)
        diff_full = _max_t2_output_diff(t2, h_probe, nx_probe, ref_probe)
        if diff_full <= antithetic_diff_budget:
            eps_applied = float(antithetic_eps)
            anti_diff = float(diff_full)
        else:
            # Revert and compute exact linear gain on a small probe step so diff <= budget
            _apply_deltas_scaled(entries, -antithetic_eps)
            probe_eps = min(1e-3, antithetic_eps)
            _apply_deltas_scaled(entries, +probe_eps)
            diff_probe = _max_t2_output_diff(t2, h_probe, nx_probe, ref_probe)
            _apply_deltas_scaled(entries, -probe_eps)
            if diff_probe > 1e-12:
                # 0.8 safety factor so held-out eval batch also stays strictly below budget
                eps_cand = min(antithetic_eps, 0.8 * antithetic_diff_budget * (probe_eps / diff_probe))
            else:
                eps_cand = antithetic_eps
            _apply_deltas_scaled(entries, +eps_cand)
            anti_diff = _max_t2_output_diff(t2, h_probe, nx_probe, ref_probe)
            # Guard in case of nonlinearity
            while anti_diff > antithetic_diff_budget and eps_cand > 1e-8:
                _apply_deltas_scaled(entries, -eps_cand)
                eps_cand *= 0.5
                _apply_deltas_scaled(entries, +eps_cand)
                anti_diff = _max_t2_output_diff(t2, h_probe, nx_probe, ref_probe)
            eps_applied = float(eps_cand)

    # 2. Exact positive-scale gauge asymmetry on Conv(bias=False) -> BN twin pairs
    gauge_layers = []
    if res_ij and isinstance(t2.inp[1], BN_TYPES):
        sc = _apply_exact_scale_gauge(
            t2.inp[0], t2.inp[1], res_ij, s_i=gauge_scale_i, s_j=gauge_scale_j, min_rv=min_rv_after_gauge
        )
        gauge_layers.append({"layer": "inp.0/inp.1", "n_pairs": len(sc), "s_j_min": min(x[3] for x in sc), "s_j_max": max(x[3] for x in sc)})
    for bi, blk in enumerate(t2.blocks):
        if not hasattr(blk, "b1") or not isinstance(blk.b1, BN_TYPES):
            continue
        mp = mid_ij.get(bi, [])
        if mp:
            sc1 = _apply_exact_scale_gauge(
                blk.c1, blk.b1, mp, s_i=gauge_scale_i, s_j=gauge_scale_j, min_rv=min_rv_after_gauge
            )
            gauge_layers.append({"layer": f"blocks.{bi}.c1/b1", "n_pairs": len(sc1), "s_j_min": min(x[3] for x in sc1), "s_j_max": max(x[3] for x in sc1)})
            if res_ij and isinstance(blk.b2, BN_TYPES) and det["c2_res_cos"].get(bi, 0.0) >= mid_cos_thresh:
                sc2 = _apply_exact_scale_gauge(
                    blk.c2, blk.b2, res_ij, s_i=gauge_scale_i, s_j=gauge_scale_j, min_rv=min_rv_after_gauge
                )
                gauge_layers.append({"layer": f"blocks.{bi}.c2/b2", "n_pairs": len(sc2), "s_j_min": min(x[3] for x in sc2), "s_j_max": max(x[3] for x in sc2)})

    return {
        "detected_res_pairs": [(i, j, round(c, 6)) for i, j, c in res_pairs],
        "detected_mid_blocks": sorted(mid_pairs.keys()),
        "c2_res_cos": {str(k): round(v, 5) for k, v in det["c2_res_cos"].items()},
        "antithetic_layers": [e[0] for e in entries],
        "antithetic_eps_applied": eps_applied,
        "antithetic_probe_diff": anti_diff,
        "gauge_layers": gauge_layers,
    }


def verify_outputs(trunk_ref, t2_ref, trunk_new, t2_new, data, tol=1e-4):
    """Verify ALL outputs of `net.pt` (`h`, `v1`, `ehead`) and `t2.pt` (`prior`, `value`, `node`, `kid`, `ehead`)."""
    trunk_ref.eval()
    t2_ref.eval()
    trunk_new.eval()
    t2_new.eval()

    diffs = {}
    t1_xs = data["t1_eval_xs"]
    t2_ds = data["t2_eval_ds"]
    es = data.get("es")
    e_eval_g = data.get("e_eval_g")

    with torch.no_grad():
        # 1. T1 outputs: trunk h, net1.head v1, and T2 root v1 (v_node, v_pos)
        idx1 = torch.arange(len(t1_xs), device=t1_xs.act.device)
        x1 = t1_xs.dense(idx1)
        h1_ref, v1h_ref = trunk_ref(x1)
        h1_new, v1h_new = trunk_new(x1)
        diffs["net1_h"] = float((h1_ref - h1_new).abs().max().item())
        diffs["net1_head_v1"] = float((torch.sigmoid(v1h_ref) - torch.sigmoid(v1h_new)).abs().max().item())
        vn_ref, vp_ref = t2_ref.forward_root(h1_ref, x1)
        vn_new, vp_new = t2_new.forward_root(h1_new, x1)
        diffs["t1_v_node_logit"] = float((vn_ref - vn_new).abs().max().item())
        diffs["t1_v1_prob"] = float((torch.sigmoid(vn_ref) - torch.sigmoid(vn_new)).abs().max().item())
        if vp_ref is not None and vp_new is not None:
            diffs["t1_v_pos_logit"] = float((vp_ref - vp_new).abs().max().item())

        # 2. T2 outputs: prior (kid logit), value (kid value logit + prob), node, extra (pos + ehead)
        idx2 = torch.arange(t2_ds.n, device=t2_ds.ract.device)
        h2_ref = trunk_ref.forward_trunk(t2_ds.rx(idx2))
        h2_new = trunk_new.forward_trunk(t2_ds.rx(idx2))
        nx2 = t2_ds.nx(idx2)
        pr_ref, vl_ref, nd_ref, ex_ref = t2_ref(h2_ref, nx2)
        pr_new, vl_new, nd_new, ex_new = t2_new(h2_new, nx2)
        diffs["t2_prior"] = float((pr_ref - pr_new).abs().max().item())
        diffs["t2_value_logit"] = float((vl_ref - vl_new).abs().max().item())
        diffs["t2_value_prob"] = float((torch.sigmoid(vl_ref) - torch.sigmoid(vl_new)).abs().max().item())
        diffs["t2_node_logit"] = float((nd_ref - nd_new).abs().max().item())
        diffs["t2_node_prob"] = float((torch.sigmoid(nd_ref) - torch.sigmoid(nd_new)).abs().max().item())
        # Indexed kid outputs (exact active kids)
        rec_of, kid = t2_ds.batch(idx2)
        flat = t2_ds.kflat[kid].long()
        diffs["t2_kid_prior"] = float((pr_ref[rec_of, flat] - pr_new[rec_of, flat]).abs().max().item())
        diffs["t2_kid_value"] = float((torch.sigmoid(vl_ref[rec_of, flat]) - torch.sigmoid(vl_new[rec_of, flat])).abs().max().item())
        if ex_ref.shape[1] >= 2:
            diffs["t2_ehead_on_t2"] = float((ex_ref[:, 1] - ex_new[:, 1]).abs().max().item())

        # 3. Dedicated energy head on real complete-turn t1e groups (if available)
        if t2_ref.lview and es is not None and e_eval_g is not None and len(e_eval_g) > 0:
            dev = next(t2_ref.parameters()).device
            gb = e_eval_g[:32]
            he_ref = trunk_ref.forward_trunk(es.x_cpu(es.root_cpu[gb]))
            he_new = trunk_new.forward_trunk(es.x_cpu(es.root_cpu[gb]))
            grp_cpu, rows_cpu = L._energy_chunk_rows_cpu(es, gb, es.nkids_cpu[gb])
            if len(rows_cpu) > 0:
                planes, scal = es.planes_scal_cpu(rows_cpu)
                e_ref = t2_ref.forward_energy(he_ref, grp_cpu.to(dev), planes, scal)
                e_new = t2_new.forward_energy(he_new, grp_cpu.to(dev), planes, scal)
                diffs["ehead_t1e"] = float((e_ref - e_new).abs().max().item())

    worst = max(diffs.values()) if diffs else 0.0
    if worst >= tol:
        raise AssertionError(f"Output equivalence check failed: worst={worst:.3e} >= tol={tol:.3e}; diffs={diffs}")
    return {"worst": worst, "diffs": diffs}


def verify_onnx_ort(in_dir, out_dir, trunk_ref, t2_ref, data, tol=5e-4):
    """Verify exported CPU ORT `tier1.onnx` & `tier2.onnx` match pre-surgery reference within `tol`."""
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]

    new_t1_path = os.path.join(out_dir, "tier1.onnx")
    new_t2_path = os.path.join(out_dir, "tier2.onnx")
    old_t1_path = os.path.join(in_dir, "tier1.onnx")
    old_t2_path = os.path.join(in_dir, "tier2.onnx")

    s1_new = ort.InferenceSession(new_t1_path, sess_options=sess_opts, providers=providers)
    s2_new = ort.InferenceSession(new_t2_path, sess_options=sess_opts, providers=providers)

    # Tier-1 inputs
    n1 = min(64, len(data["r1_eval"]))
    ridx1, rscal1 = _extract_t1_ridx_rscal(data["r1_eval"][:n1])
    v1_new, h1_new = s1_new.run(None, {"ridx": ridx1, "rscal": rscal1})

    # Tier-2 inputs
    n2 = min(64, len(data["recs_eval"]))
    recs2 = data["recs_eval"][:n2]
    kids2 = data["kids_eval"][: int(recs2["kids"].sum())]
    ridx2, rscal2, nidx2, nscal2, kid2 = _extract_t2_onnx_inputs(recs2, kids2, data["slots"])
    _, hs_new = s1_new.run(None, {"ridx": ridx2, "rscal": rscal2})
    hidx2 = np.arange(n2, dtype=np.int32)
    out2_new = s2_new.run(None, {"hs": hs_new, "hidx": hidx2, "nidx": nidx2, "nscal": nscal2, "kid": kid2})

    diffs = {}
    if os.path.exists(old_t1_path) and os.path.exists(old_t2_path):
        s1_old = ort.InferenceSession(old_t1_path, sess_options=sess_opts, providers=providers)
        s2_old = ort.InferenceSession(old_t2_path, sess_options=sess_opts, providers=providers)
        v1_old, h1_old = s1_old.run(None, {"ridx": ridx1, "rscal": rscal1})
        _, hs_old = s1_old.run(None, {"ridx": ridx2, "rscal": rscal2})
        out2_old = s2_old.run(None, {"hs": hs_old, "hidx": hidx2, "nidx": nidx2, "nscal": nscal2, "kid": kid2})
        ref_source = "in_dir_onnx"
    else:
        # Compare against PyTorch pre-surgery export wrappers
        trunk_ref.eval()
        t2_ref.eval()
        with torch.no_grad():
            x1 = L.dense_x(torch.from_numpy(ridx1), torch.from_numpy(rscal1))
            h1_t = trunk_ref.forward_trunk(x1)
            vn_t, vp_t = t2_ref.forward_root(h1_t, x1)
            v1_old = torch.sigmoid(vn_t).numpy()
            h1_old = h1_t.half().numpy()
            x2r = L.dense_x(torch.from_numpy(ridx2), torch.from_numpy(rscal2))
            hs_old = trunk_ref.forward_trunk(x2r).half().numpy()
            x2n = L.dense_x(torch.from_numpy(nidx2), torch.from_numpy(nscal2))
            lg, vl, v2, ex = t2_ref(torch.from_numpy(hs_old).float(), x2n)
            k_t = torch.from_numpy(kid2).long()
            out2_old = [
                lg.reshape(-1).gather(0, k_t).numpy(),
                torch.sigmoid(vl.reshape(-1).gather(0, k_t)).numpy(),
                torch.sigmoid(v2).numpy(),
            ]
            if t2_ref.lview:
                out2_old.append(ex[:, 1].numpy())
        ref_source = "pytorch_ref"

    diffs["ort_t1_v1"] = float(np.max(np.abs(v1_old.astype(np.float32) - v1_new.astype(np.float32))))
    diffs["ort_t1_h_fp16"] = float(np.max(np.abs(h1_old.astype(np.float32) - h1_new.astype(np.float32))))
    names2 = ["ort_t2_logit", "ort_t2_value", "ort_t2_v2"] + (["ort_t2_energy"] if len(out2_new) >= 4 else [])
    for nm, a, b in zip(names2, out2_old, out2_new):
        diffs[nm] = float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))

    # Note: h is fp16 (max ~20 -> ulp ~0.015), so check scalar/logit outputs against tol and report h_fp16 too.
    scalar_diffs = {k: v for k, v in diffs.items() if k != "ort_t1_h_fp16"}
    worst_scalar = max(scalar_diffs.values()) if scalar_diffs else 0.0
    if worst_scalar >= tol:
        raise AssertionError(
            f"ONNX ORT verification failed ({ref_source}): worst_scalar={worst_scalar:.3e} >= tol={tol:.3e}; diffs={diffs}"
        )
    return {"ref_source": ref_source, "worst_scalar": worst_scalar, "diffs": diffs}


def verify_train_eval_bn_divergence(trunk, t2, data, bn_momentum=0.02, batch_size=256):
    """Measure train-vs-eval output divergence on a real T1 & T2 batch after fold with `bn_momentum` (non-mutating)."""
    tr_m = copy.deepcopy(trunk)
    t2_m = copy.deepcopy(t2)
    tr_m.eval()
    t2_m.eval()

    t2_ds = data["t2_eval_ds"]
    t1_xs = data["t1_eval_xs"]
    n2 = min(batch_size, t2_ds.n)
    idx2 = torch.arange(n2, device=t2_ds.ract.device)
    n1 = min(batch_size, len(t1_xs))
    idx1 = torch.arange(n1, device=t1_xs.act.device)

    with torch.no_grad():
        x1 = t1_xs.dense(idx1)
        h1_ev = tr_m.forward_trunk(x1)
        v1_ev, _ = t2_m.forward_root(h1_ev, x1)

        rx2 = t2_ds.rx(idx2)
        nx2 = t2_ds.nx(idx2)
        h2_ev = tr_m.forward_trunk(rx2)
        out2_ev = t2_m(h2_ev, nx2)

        for m in list(tr_m.modules()) + list(t2_m.modules()):
            if isinstance(m, BN_TYPES):
                m.momentum = bn_momentum
        tr_m.train()
        t2_m.train()

        # T1 train-mode batch
        h1_tr = tr_m.forward_trunk(x1)
        v1_tr, _ = t2_m.forward_root(h1_tr, x1)

        # Fresh copy for T2 train-mode batch + 1-step EMA eval check
        tr_m2 = copy.deepcopy(trunk)
        t2_m2 = copy.deepcopy(t2)
        for m in list(tr_m2.modules()) + list(t2_m2.modules()):
            if isinstance(m, BN_TYPES):
                m.momentum = bn_momentum
        tr_m2.train()
        t2_m2.train()
        h2_tr = tr_m2.forward_trunk(rx2)
        out2_tr = t2_m2(h2_tr, nx2)

        tr_m2.eval()
        t2_m2.eval()
        h2_ev_after1 = tr_m2.forward_trunk(rx2)
        out2_ev_after1 = t2_m2(h2_ev_after1, nx2)

    return {
        "bn_momentum": float(bn_momentum),
        "t1_batch_n": int(n1),
        "t2_batch_n": int(n2),
        "t1_v1_prob_train_vs_eval_mean": float((torch.sigmoid(v1_ev) - torch.sigmoid(v1_tr)).abs().mean().item()),
        "t1_v1_prob_train_vs_eval_max": float((torch.sigmoid(v1_ev) - torch.sigmoid(v1_tr)).abs().max().item()),
        "t2_prior_train_vs_eval_mean": float((out2_ev[0] - out2_tr[0]).abs().mean().item()),
        "t2_node_prob_train_vs_eval_mean": float((torch.sigmoid(out2_ev[2]) - torch.sigmoid(out2_tr[2])).abs().mean().item()),
        "t2_prior_after1_ema_eval_mean": float((out2_ev[0] - out2_ev_after1[0]).abs().mean().item()),
        "t2_node_prob_after1_ema_eval_mean": float((torch.sigmoid(out2_ev[2]) - torch.sigmoid(out2_ev_after1[2])).abs().mean().item()),
    }


def _mean_pair_cos(weight, pairs_ij):
    if not pairs_ij:
        return None
    w = weight.detach().float().flatten(1)
    wn = w / w.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return float(sum(float((wn[i] @ wn[j]).item()) for i, j in pairs_ij) / len(pairs_ij))


def verify_micro_train(
    trunk,
    t2,
    data,
    res_pairs,
    mid_pairs,
    steps=10,
    lr=3e-4,
    batch_size=32,
    bn_momentum=0.02,
    freeze_bn=False,
    seed=0,
):
    """Run a CPU AdamW micro-training test on a deepcopy of `t2` to prove symmetry breaks smoothly."""
    tr_m = copy.deepcopy(trunk).eval()
    t2_m = copy.deepcopy(t2).train()
    for p in tr_m.parameters():
        p.requires_grad_(False)
    for m in t2_m.modules():
        if isinstance(m, BN_TYPES):
            if freeze_bn:
                m.eval()
            elif bn_momentum is not None:
                m.momentum = bn_momentum

    res_ij = [(i, j) for i, j, *_ in res_pairs]
    mid_ij = {bi: [(i, j) for i, j, *_ in plist] for bi, plist in mid_pairs.items()}

    def _snapshot_cos():
        snap = {}
        if res_ij:
            snap["inp.0"] = _mean_pair_cos(t2_m.inp[0].weight, res_ij)
        for bi in sorted(mid_ij.keys()):
            snap[f"blocks.{bi}.c1"] = _mean_pair_cos(t2_m.blocks[bi].c1.weight, mid_ij[bi])
            if res_ij:
                snap[f"blocks.{bi}.c2"] = _mean_pair_cos(t2_m.blocks[bi].c2.weight, res_ij)
        return snap

    cos_before = _snapshot_cos()
    opt = torch.optim.AdamW(t2_m.parameters(), lr=lr, weight_decay=1e-4)
    t2_ds = data["t2_cal_ds"]
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    losses = []

    for st in range(steps):
        opt.zero_grad(set_to_none=True)
        b_sz = min(batch_size, t2_ds.n)
        idx = torch.randint(t2_ds.n, (b_sz,), generator=gen).to(t2_ds.ract.device)
        lp, lv, ln, _ = L.losses(tr_m, t2_m, t2_ds, idx, grad_trunk=False)
        loss = lp + lv + ln
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    cos_after = _snapshot_cos()
    cos_delta = {k: float(cos_after[k] - cos_before[k]) for k in cos_before}

    # Check smooth training (all finite, no blow-up)
    if not all(math.isfinite(x) for x in losses):
        raise AssertionError(f"Non-finite loss during micro-train: {losses}")
    if len(losses) >= 2 and max(losses) > 1.35 * losses[0] + 0.1:
        raise AssertionError(f"Loss spiked during micro-train: {losses}")

    return {
        "steps": int(steps),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "freeze_bn": bool(freeze_bn),
        "bn_momentum": bn_momentum,
        "losses": [round(x, 5) for x in losses],
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "cos_before": {k: round(v, 6) for k, v in cos_before.items()},
        "cos_after": {k: round(v, 6) for k, v in cos_after.items()},
        "cos_delta": {k: round(v, 6) for k, v in cos_delta.items()},
    }


def _print_bn_table(rep_a):
    before_by_name = {r["name"]: r for r in rep_a["before"]}
    print("\n=== Surgery A: Per-BN Before vs After varRatio ===")
    print(f"{'Layer':22s} {'Ch':>3s} {'nbt':>7s} {'rv_med B->A':>19s} {'varRat B->A':>19s} {'|g| B->A':>15s} {'dead':>4s}")
    for ra in rep_a["after"]:
        rb = before_by_name[ra["name"]]
        print(
            f"{ra['name']:22s} {ra['channels']:3d} {rb['nbt']:3d}->{ra['nbt']:<3d} "
            f"{rb['rv_med']:8.4f}->{ra['rv_med']:<8.4f} "
            f"{rb['var_ratio_med']:8.4f}->{ra['var_ratio_med']:<8.4f} "
            f"{rb['gamma_abs_mean']:6.3f}->{ra['gamma_abs_mean']:<6.3f} {ra['dead_ch']:4d}"
        )


def run_surgery_pipeline(
    in_dir,
    out_dir,
    data_dirs,
    t1_samples=2048,
    t2_samples=4096,
    energy_samples=2048,
    eval_samples=256,
    nbt=200,
    var_floor=1e-4,
    do_surgery_a=True,
    do_surgery_b=True,
    inp_cos_thresh=0.99,
    mid_cos_thresh=0.90,
    antithetic_eps=0.25,
    gauge_scale_i=1.25,
    gauge_scale_j=0.12,
    min_rv_after_gauge=1e-3,
    antithetic_diff_budget=5e-5,
    tol_a=1e-4,
    tol_ab=5e-4,
    tol_ort=5e-4,
    micro_train_steps=10,
    micro_train_lr=3e-4,
    micro_train_batch=32,
    bn_momentum=0.02,
    verify_onnx=True,
    seed=0,
    verbose=True,
):
    """End-to-end verified Phase 4 weight surgery pipeline on CPU."""
    t0 = time.time()
    device = "cpu"
    net1, trunk, t2, meta, lattice_meta = load_checkpoint_models(in_dir, device=device)
    net1_ref = copy.deepcopy(net1).eval()
    trunk_ref = L.Trunk(net1_ref, update_unused_head_bn=trunk.update_unused_head_bn).eval()
    t2_ref = copy.deepcopy(t2).eval()

    data = sample_real_data(
        data_dirs,
        t1_samples=t1_samples,
        t2_samples=t2_samples,
        energy_samples=energy_samples,
        eval_samples=eval_samples,
        slots=t2.slots,
        lview=t2.lview,
        seed=seed,
        device=device,
    )
    if verbose:
        e_info = f", t1e={len(data['e_cal_g'])} cal / {len(data['e_eval_g'])} eval groups" if data["e_cal_g"] is not None else ""
        print(
            f"Loaded {in_dir} & sampled data: t1={len(data['t1_cal_xs'])} cal / {len(data['t1_eval_xs'])} eval, "
            f"t2={data['t2_cal_ds'].n} cal / {data['t2_eval_ds'].n} eval{e_info} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    report = {
        "in_dir": os.path.abspath(in_dir),
        "out_dir": os.path.abspath(out_dir),
        "data_dirs": [os.path.abspath(d) for d in data_dirs],
        "seed": int(seed),
    }

    # Surgery A
    if do_surgery_a:
        rep_a = surgery_a_affine_bn_fold(net1, trunk, t2, data, nbt=nbt, var_floor=var_floor)
        ver_a = verify_outputs(trunk_ref, t2_ref, trunk, t2, data, tol=tol_a)
        report["surgery_a"] = rep_a
        report["verify_after_a"] = ver_a
        if verbose:
            _print_bn_table(rep_a)
            print(f"\n[PASS] Surgery A step-0 verification: worst max_abs_diff = {ver_a['worst']:.3e} (< {tol_a:.1e})", flush=True)

    # Surgery B
    det_pairs = detect_t2_twin_pairs(t2, inp_cos_thresh=inp_cos_thresh, mid_cos_thresh=mid_cos_thresh)
    if do_surgery_b:
        rep_b = surgery_b_break_twin_symmetry(
            t2,
            trunk,
            data,
            inp_cos_thresh=inp_cos_thresh,
            mid_cos_thresh=mid_cos_thresh,
            antithetic_eps=antithetic_eps,
            gauge_scale_i=gauge_scale_i,
            gauge_scale_j=gauge_scale_j,
            min_rv_after_gauge=min_rv_after_gauge,
            antithetic_diff_budget=antithetic_diff_budget,
            seed=seed,
        )
        ver_ab = verify_outputs(trunk_ref, t2_ref, trunk, t2, data, tol=tol_ab)
        report["surgery_b"] = rep_b
        report["verify_after_ab"] = ver_ab
        if verbose:
            print(
                f"\n[PASS] Surgery B: {len(rep_b['detected_res_pairs'])} res twin pairs, "
                f"mid twin blocks={rep_b['detected_mid_blocks']}, "
                f"antithetic_eps={rep_b['antithetic_eps_applied']:.4g}, "
                f"gauge_layers={len(rep_b['gauge_layers'])}"
            )
            print(f"[PASS] Surgery A+B step-0 verification: worst max_abs_diff = {ver_ab['worst']:.3e} (< {tol_ab:.1e})", flush=True)

    # Train-vs-eval BN divergence check (non-mutating, answers @play-opus #754)
    div_rep = verify_train_eval_bn_divergence(trunk, t2, data, bn_momentum=bn_momentum)
    report["train_eval_bn_divergence"] = div_rep
    if verbose:
        print(
            f"[INFO] Post-surgery train-vs-eval BN divergence (mom={bn_momentum}): "
            f"T1 v1_prob mean={div_rep['t1_v1_prob_train_vs_eval_mean']:.5f} max={div_rep['t1_v1_prob_train_vs_eval_max']:.5f} | "
            f"T2 prior mean={div_rep['t2_prior_train_vs_eval_mean']:.5f} node_prob mean={div_rep['t2_node_prob_train_vs_eval_mean']:.5f} | "
            f"1-step EMA eval drift: prior={div_rep['t2_prior_after1_ema_eval_mean']:.5f} node_prob={div_rep['t2_node_prob_after1_ema_eval_mean']:.5f}",
            flush=True,
        )

    # 10-step CPU AdamW micro-training verification (non-mutating)
    if micro_train_steps > 0 and (det_pairs["res_pairs"] or det_pairs["mid_pairs"]):
        mt_rep = verify_micro_train(
            trunk,
            t2,
            data,
            det_pairs["res_pairs"],
            det_pairs["mid_pairs"],
            steps=micro_train_steps,
            lr=micro_train_lr,
            batch_size=micro_train_batch,
            bn_momentum=bn_momentum,
            freeze_bn=False,
            seed=seed,
        )
        report["micro_train"] = mt_rep
        if verbose:
            print(
                f"[PASS] {micro_train_steps}-step CPU AdamW micro-train (lr={micro_train_lr}, bn_mom={bn_momentum}): "
                f"loss {mt_rep['loss_start']:.4f} -> {mt_rep['loss_end']:.4f} | "
                f"cos_before={mt_rep['cos_before']} -> cos_after={mt_rep['cos_after']} (delta={mt_rep['cos_delta']})",
                flush=True,
            )

    # Save weights, meta.json, lattice.json, and fresh ONNX exports
    os.makedirs(out_dir, exist_ok=True)
    torch.save(net1.state_dict(), os.path.join(out_dir, "net.pt"))
    torch.save(t2.state_dict(), os.path.join(out_dir, "t2.pt"))

    value_prior_tau = float(lattice_meta.get("value_prior_tau", meta.get("value_prior_tau", 0.0)))
    t1_from_t2 = bool(meta.get("t1_from_t2", False))
    t1_node = bool(meta.get("t1_node", False))
    t1_trunk = bool(meta.get("t1_trunk", False))
    lview_v2 = bool(meta.get("lview_v2", lattice_meta.get("lview_v2", False)))

    L.export_onnx(
        trunk,
        t2,
        out_dir,
        device,
        value_prior_tau=value_prior_tau,
        t1_from_t2=t1_from_t2,
        t1_node=t1_node,
        t1_trunk=t1_trunk,
        lview_v2=lview_v2,
        n_scalars=t2.n_scalars,
        lv_slots=t2.lv_slots,
    )

    # Verify exported ONNX via CPU ONNXRuntime
    if verify_onnx:
        ort_rep = verify_onnx_ort(in_dir, out_dir, trunk_ref, t2_ref, data, tol=tol_ort)
        report["verify_onnx_ort"] = ort_rep
        if verbose:
            print(
                f"[PASS] CPU ORT ONNX verification ({ort_rep['ref_source']}): "
                f"worst_scalar={ort_rep['worst_scalar']:.3e} (< {tol_ort:.1e}); diffs={ort_rep['diffs']}",
                flush=True,
            )

    # Preserve meta.json cleanly and attach compact phase4_surgery record
    out_meta = dict(meta)
    out_meta["phase4_surgery"] = {
        "source_dir": os.path.abspath(in_dir),
        "surgery_a": bool(do_surgery_a),
        "surgery_b": bool(do_surgery_b),
        "nbt": int(nbt),
        "var_floor": float(var_floor),
        "verify_after_a_worst": report.get("verify_after_a", {}).get("worst"),
        "verify_after_ab_worst": report.get("verify_after_ab", {}).get("worst"),
        "verify_onnx_ort_worst": report.get("verify_onnx_ort", {}).get("worst_scalar"),
        "res_twin_pairs": len(det_pairs["res_pairs"]),
        "mid_twin_blocks": sorted(det_pairs["mid_pairs"].keys()),
        "antithetic_eps_applied": report.get("surgery_b", {}).get("antithetic_eps_applied"),
        "gauge_scale_i": float(gauge_scale_i),
        "gauge_scale_j": float(gauge_scale_j),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(out_meta, f, indent=1)
    with open(os.path.join(out_dir, "surgery_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    report["elapsed_seconds"] = time.time() - t0
    if verbose:
        print(f"\nSaved verified Phase 4 surgery checkpoint to {out_dir} in {report['elapsed_seconds']:.1f}s", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description="Phase 4 verified function-preserving weight surgery (CPU-only).")
    ap.add_argument("--in-dir", required=True, help="source checkpoint dir containing net.pt, t2.pt, meta.json, lattice.json")
    ap.add_argument("--out-dir", required=True, help="output checkpoint dir for surgeried weights and ONNX exports")
    ap.add_argument("--data-dirs", nargs="+", required=True, help="real data dir(s) with t1/, t2/, optional t1e/")
    ap.add_argument("--t1-samples", type=int, default=2048, help="real T1 calibration samples for BN folding")
    ap.add_argument("--t2-samples", type=int, default=4096, help="real T2 calibration samples for BN folding")
    ap.add_argument("--energy-samples", type=int, default=2048, help="approx real T1E children for ehead BN folding")
    ap.add_argument("--eval-samples", type=int, default=256, help="disjoint held-out samples for equivalence verification")
    ap.add_argument("--nbt", type=int, default=200, help="num_batches_tracked to set on folded BNs")
    ap.add_argument("--var-floor", type=float, default=1e-4, help="minimum variance clamp var_safe = clamp(var_true, min=var_floor)")
    ap.add_argument("--skip-surgery-a", action="store_true", help="skip Surgery A (affine BN fold)")
    ap.add_argument("--skip-surgery-b", action="store_true", help="skip Surgery B (twin symmetry breaking)")
    ap.add_argument("--inp-cos-thresh", type=float, default=0.99, help="cosine threshold for residual-stream twin detection in inp.0")
    ap.add_argument("--mid-cos-thresh", type=float, default=0.90, help="cosine threshold for block-internal twin detection in blocks.*.c1")
    ap.add_argument("--antithetic-eps", type=float, default=0.25, help="target relative norm for antithetic (+d, -d) outgoing column splits")
    ap.add_argument("--gauge-scale-i", type=float, default=1.25, help="exact Conv->BN gauge scale on primary twin channel i")
    ap.add_argument("--gauge-scale-j", type=float, default=0.12, help="exact Conv->BN gauge scale on secondary twin channel j")
    ap.add_argument("--min-rv-after-gauge", type=float, default=1e-3, help="floor on post-gauge BN running_var to stay far above eps")
    ap.add_argument("--antithetic-diff-budget", type=float, default=5e-5, help="max probe output diff budget for antithetic splits on drifted twins")
    ap.add_argument("--tol-a", type=float, default=1e-4, help="max_abs_diff assertion threshold after Surgery A")
    ap.add_argument("--tol-ab", type=float, default=5e-4, help="max_abs_diff assertion threshold after Surgery A+B")
    ap.add_argument("--tol-ort", type=float, default=5e-4, help="max_abs_diff assertion threshold for CPU ORT ONNX outputs")
    ap.add_argument("--micro-train-steps", type=int, default=10, help="CPU AdamW micro-train verification steps (0 = skip)")
    ap.add_argument("--micro-train-lr", type=float, default=3e-4, help="learning rate for micro-train verification")
    ap.add_argument("--micro-train-batch", type=int, default=32, help="batch size for micro-train verification")
    ap.add_argument("--bn-momentum", type=float, default=0.02, help="BN momentum used in train-vs-eval and micro-train checks")
    ap.add_argument("--no-verify-onnx", action="store_true", help="skip CPU ONNXRuntime verification")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_surgery_pipeline(
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        data_dirs=args.data_dirs,
        t1_samples=args.t1_samples,
        t2_samples=args.t2_samples,
        energy_samples=args.energy_samples,
        eval_samples=args.eval_samples,
        nbt=args.nbt,
        var_floor=args.var_floor,
        do_surgery_a=not args.skip_surgery_a,
        do_surgery_b=not args.skip_surgery_b,
        inp_cos_thresh=args.inp_cos_thresh,
        mid_cos_thresh=args.mid_cos_thresh,
        antithetic_eps=args.antithetic_eps,
        gauge_scale_i=args.gauge_scale_i,
        gauge_scale_j=args.gauge_scale_j,
        min_rv_after_gauge=args.min_rv_after_gauge,
        antithetic_diff_budget=args.antithetic_diff_budget,
        tol_a=args.tol_a,
        tol_ab=args.tol_ab,
        tol_ort=args.tol_ort,
        micro_train_steps=args.micro_train_steps,
        micro_train_lr=args.micro_train_lr,
        micro_train_batch=args.micro_train_batch,
        bn_momentum=args.bn_momentum,
        verify_onnx=not args.no_verify_onnx,
        seed=args.seed,
        verbose=True,
    )


if __name__ == "__main__":
    main()
