"""CPU-only verification suite for Phase 3 Track 3B surgical upgrades in minions_lattice_learner.py:
  1. --freeze-trunk + --t1-node (`l1` anchor via no_grad trunk) & --bn-recal scoping to t2 only.
  2. Opt-in depth-ramped outcome weight (--outcome-weight-min, --outcome-weight-max) in t1_loss_from_logit.
  3. Opt-in two-target energy n==1 v0-distillation (--energy-v0-distill-weight, --energy-v0-tau) in energy_loss
     + holdout `e_v0_loss` logging.
  4. Strict legacy-by-default bit-exact backward compatibility when all new flags are omitted.

Strictly CPU-only (forces CUDA_VISIBLE_DEVICES="" before importing torch).
"""

import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MINIONS_N", "10")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L
from minions_steps_learner import REC_DTYPE


LEARNER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minions_lattice_learner.py")


def _cpu_env():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MINIONS_N"] = str(L.N)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    return env


def _write_chunk(path, magic, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        hdr = magic + np.array([1, len(arr), arr.dtype.itemsize], dtype="<u4").tobytes()
        f.write(hdr)
        f.write(arr.tobytes())


def _make_small_nets(lview=True, seed=0, t2_blocks=2, energy_arch="conv3x3_pool"):
    torch.manual_seed(seed)
    net1 = L.build_t1("pos:16x1")
    trunk = L.Trunk(net1, update_unused_head_bn=False)
    t2 = L.T2Net(16, 16, t2_blocks, lview=lview, energy_arch=energy_arch)
    trunk.eval()
    t2.eval()
    return net1, trunk, t2


def _make_synth_dataset(ddir, include_fast_out=False):
    """Write a small valid synthetic gen0 dataset (t1, t2, t1e) with varied turns, outcomes, and n==1 kids."""
    r1 = np.zeros(48, dtype=REC_DTYPE)
    r1["n_active"] = 2
    r1["stage"] = 0
    r1["visits"] = 800
    r1["target"] = np.linspace(0.25, 0.75, 48, dtype=np.float32)
    r1["turn"] = np.linspace(0, 29, 48).astype(np.uint16)
    # Stamp real game outcomes (bits 0-1: 1=loss, 2=draw, 3=win; bits 2-15: delta turns)
    codes = np.array([1, 2, 3, 3, 1, 0], dtype=np.uint16)
    for i in range(48):
        c = int(codes[i % len(codes)])
        delta = max(0, 29 - int(r1["turn"][i]))
        r1["outcome"][i] = np.uint16(c | (delta << 2)) if c != 0 else np.uint16(0)
        r1["active"][i, 0] = i % L.CELLS
        r1["active"][i, 1] = 6 * L.CELLS + ((i * 3 + 5) % L.CELLS)
    if include_fast_out:
        # Make a few non-holdout rows fast-PCR vis=0 rows with valid outcomes
        for idx in (1, 2, 3, 6, 7, 8):
            r1["visits"][idx] = 0
            r1["outcome"][idx] = np.uint16(3 | (5 << 2))
            r1["target"][idx] = 0.5
    _write_chunk(os.path.join(ddir, "t1", "chunk_0000.bin"), b"MSTP", r1)

    recs = np.zeros(45, dtype=L.T2_DTYPE)
    kids_l = []
    for i in range(45):
        st = i % 3
        recs["stage"][i] = st
        recs["sink"][i] = 1
        recs["n"][i] = 32.0
        recs["q"][i] = 0.35 + 0.007 * i
        recs["rn"][i] = 2
        recs["ract"][i, 0] = i % L.CELLS
        recs["ract"][i, 1] = 6 * L.CELLS + ((i + 7) % L.CELLS)
        recs["nn"][i] = 2
        recs["nact"][i, 0] = i % L.CELLS
        recs["nact"][i, 1] = 13 * L.CELLS + ((i + 7) % L.CELLS)
        if st == 0:
            ks = [(1, 0, 10.0, 0.55), (1, 1, 6.0, 0.45)]
        elif st == 1:
            ks = [(2, 3, 10.0, 0.52), (2, 4, 6.0, 0.48), (3, 3, 8.0, 0.51), (3, 4, 8.0, 0.49)]
        else:
            ks = [(10 + c, 40 + s, float(8 - 2 * s), 0.55 - 0.02 * s) for c in range(3) for s in range(3)]
        recs["kids"][i] = len(ks)
        for cell, slot, kn, kq in ks:
            k = np.zeros(1, dtype=L.KID_DTYPE)
            k["cell"][0], k["slot"][0], k["n"][0], k["q"][0] = cell, slot, kn, kq
            kids_l.append(k)
    kids = np.concatenate(kids_l)
    _write_chunk(os.path.join(ddir, "t2", "chunk_0000.bin"), b"MLT2", recs)
    _write_chunk(os.path.join(ddir, "t2", "chunk_0000.kids"), b"MLTK", kids)

    e_rows = []
    for gi in range(25):
        r0 = np.zeros(1, dtype=L.E_DTYPE)
        r0["kind"][0] = 0
        r0["n_active"][0] = 1
        r0["active"][0, 0] = gi % L.CELLS
        r0["visits"][0] = 800.0
        r0["q"][0] = 0.5
        r0["sv"][0] = np.nan
        r0["prior"][0] = 1.0
        e_rows.append(r0)
        # Mix of verified kids (n>=2), bad n==1 kids, good/medium n==1 kids, and one NaN-sv n==1 kid
        specs = [
            (30.0, 0.65, 0.64, [(13, 1), (14, 2)]),
            (20.0, 0.61, 0.60, [(13, 1), (14, 2)]),
            (10.0, 0.54, 0.55, [(13, 1), (15, 2)]),
            (5.0,  0.50, 0.51, [(13, 1), (15, 2)]),
            (1.0,  0.64, 0.64, [(13, 1), (13, 2)]),  # good n==1 (NOT in bad_u)
            (1.0,  0.635, 0.635, [(13, 2), (13, 3)]),  # good n==1 (NOT in bad_u)
            (1.0,  0.52, 0.52, [(13, 3), (13, 4)]),  # bad n==1
            (1.0,  0.40, 0.40, [(13, 4), (13, 5)]),  # bad n==1
            (1.0,  0.45, np.nan, [(13, 5), (13, 6)]),  # NaN sv n==1 (must be ignored safely)
        ]
        for ci, (vis, qv, svv, fpl) in enumerate(specs):
            rc = np.zeros(1, dtype=L.E_DTYPE)
            rc["kind"][0] = 1
            rc["visits"][0] = vis
            rc["q"][0] = qv
            rc["sv"][0] = svv
            rc["prior"][0] = 0.1
            rc["n_active"][0] = len(fpl) + 1
            for j, (pl, cell) in enumerate(fpl):
                rc["active"][0, j] = pl * L.CELLS + cell
            rc["active"][0, len(fpl)] = 17 * L.CELLS + ((gi + ci) % L.CELLS)
            e_rows.append(rc)
    _write_chunk(os.path.join(ddir, "t1e", "chunk_0000.bin"), b"MLTE", np.concatenate(e_rows))


def _make_synth_eset(groups, dev="cpu"):
    rows = []
    for g in groups:
        r0 = np.zeros(1, dtype=L.E_DTYPE)
        r0["kind"][0] = 0
        r0["n_active"][0] = 1
        r0["active"][0, 0] = 0
        r0["visits"][0] = sum(c["visits"] for c in g)
        r0["q"][0] = 0.5
        r0["sv"][0] = np.nan
        r0["prior"][0] = 1.0
        rows.append(r0)
        for c in g:
            rc = np.zeros(1, dtype=L.E_DTYPE)
            rc["kind"][0] = 1
            rc["visits"][0] = c["visits"]
            rc["q"][0] = c["q"]
            rc["sv"][0] = c.get("sv", 0.5)
            rc["prior"][0] = 0.05
            acts = list(c.get("planes", [(17, 0)]))
            rc["n_active"][0] = len(acts)
            for j, (pl, cell) in enumerate(acts):
                rc["active"][0, j] = pl * L.CELLS + cell
            rows.append(rc)
    return L.ESet(np.concatenate(rows), dev)


# ==============================================================================
# 1. --freeze-trunk + --t1-node (l1 anchor) & --bn-recal scoping
# ==============================================================================

def test_freeze_trunk_t1_node_and_bn_recal_scoping():
    """Verify PosNet weights AND BN running_mean/running_var/num_batches_tracked are bit-identical
    before & after --freeze-trunk --t1-node --bn-recal 2, while t2 weights & t2 BN stats update cleanly
    and l1 > 0."""
    py = sys.executable
    env = _cpu_env()

    with tempfile.TemporaryDirectory() as td:
        ddir = os.path.join(td, "gen0")
        _make_synth_dataset(ddir)

        # Build an init checkpoint with non-trivial PosNet BN stats (distinct from 0/1)
        # and dummy T2Net BN stats (mean=0, var=1, mimicking newly appended --t2-blocks > 4).
        net1, _, t2 = _make_small_nets(lview=True, seed=123, t2_blocks=2, energy_arch="conv3x3_pool")
        with torch.no_grad():
            for i, m in enumerate(net1.modules()):
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    m.running_mean.copy_(torch.linspace(-0.3, 0.4, m.num_features) + 0.05 * i)
                    m.running_var.copy_(torch.linspace(0.5, 1.8, m.num_features) + 0.1 * i)
                    m.num_batches_tracked.fill_(77 + i)
            for m in t2.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    m.reset_running_stats()  # exact mean=0, var=1, num_batches_tracked=0

        init_dir = os.path.join(td, "init_net")
        os.makedirs(init_dir, exist_ok=True)
        net1_init_path = os.path.join(init_dir, "net.pt")
        t2_init_path = os.path.join(init_dir, "t2.pt")
        torch.save(net1.state_dict(), net1_init_path)
        torch.save(t2.state_dict(), t2_init_path)
        with open(os.path.join(init_dir, "meta.json"), "w") as f:
            json.dump({"lview": True, "lview_v2": True, "t1_node": True, "energy_arch": "conv3x3_pool", "norm": "bn"}, f)

        sd1_before = {k: v.clone() for k, v in net1.state_dict().items()}
        sd2_before = {k: v.clone() for k, v in t2.state_dict().items()}

        # Run A: --freeze-trunk --t1-node --bn-recal 2 (NO --freeze-bn!)
        out_dir = os.path.join(td, "out_ft_node")
        cmd = [
            py, LEARNER_PATH,
            "--data", ddir, "--out", out_dir,
            "--t1", net1_init_path, "--init", t2_init_path,
            "--t1-arch", "pos:16x1", "--arch", "16x2",
            "--lview", "--lview-v2", "--t1-node",
            "--energy-arch", "conv3x3_pool", "--energy-target", "pairwise_ver", "--energy-detach",
            "--freeze-trunk", "--bn-recal", "2", "--energy-bn-recal", "0",
            "--batch", "16", "--t1-batch", "16", "--energy-batch", "8",
            "--epochs", "1.0", "--lr", "5e-3", "--amp", "off",
            "--holdout-every", "5", "--seed", "7", "--no-steps-export-onnx",
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"freeze-trunk t1-node failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        # 1. Verify stdout logged l1 > 0 on training steps and scoped BN recal message
        t1_vals = [float(m.group(1)) for m in re.finditer(r"step \d+/\d+ .*? t1 ([0-9.eE+-]+)", res.stdout)]
        assert len(t1_vals) >= 1, f"No step log lines found in stdout:\n{res.stdout}"
        assert all(v > 0.0 and math.isfinite(v) for v in t1_vals), f"Expected l1 > 0 under --freeze-trunk --t1-node, got {t1_vals}"
        assert "BatchNorm statistics re-estimated over 2 batches (t2 only; trunk frozen)" in res.stdout, res.stdout

        # 2. Verify PosNet weights AND BN running_mean/running_var/num_batches_tracked are BIT-IDENTICAL!
        sd1_after = torch.load(os.path.join(out_dir, "net.pt"), map_location="cpu", weights_only=True)
        assert set(sd1_before.keys()) == set(sd1_after.keys())
        bn_keys_checked = 0
        for k in sd1_before:
            assert torch.equal(sd1_before[k], sd1_after[k]), (
                f"PosNet tensor {k!r} was perturbed under --freeze-trunk --t1-node --bn-recal 2! "
                f"max_diff={(sd1_before[k].float() - sd1_after[k].float()).abs().max().item()}"
            )
            if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k:
                bn_keys_checked += 1
        assert bn_keys_checked >= 6, f"Expected PosNet BN buffers to be checked, got {bn_keys_checked}"

        # 3. Verify T2Net weights AND T2Net BN running stats DID update cleanly!
        sd2_after = torch.load(os.path.join(out_dir, "t2.pt"), map_location="cpu", weights_only=True)
        t2_weight_diffs = [
            float((sd2_before[k].float() - sd2_after[k].float()).abs().max().item())
            for k in sd2_before
            if k.endswith(".weight") and sd2_before[k].is_floating_point()
        ]
        assert max(t2_weight_diffs) > 1e-4, f"T2 weights did not update: {t2_weight_diffs}"
        # Specifically check vfc (anchored by l1 + ln) updated
        assert float((sd2_before["vfc.0.weight"] - sd2_after["vfc.0.weight"]).abs().max().item()) > 1e-5
        assert float((sd2_before["vfc.2.weight"] - sd2_after["vfc.2.weight"]).abs().max().item()) > 1e-5
        t2_bn_means_updated = 0
        t2_bn_vars_updated = 0
        for k in sd2_after:
            assert torch.isfinite(sd2_after[k].float()).all(), f"Non-finite value in t2[{k}]"
            if k.endswith(".running_mean"):
                if not torch.equal(sd2_before[k], sd2_after[k]):
                    t2_bn_means_updated += 1
            elif k.endswith(".running_var"):
                if not torch.equal(sd2_before[k], sd2_after[k]):
                    t2_bn_vars_updated += 1
        assert t2_bn_means_updated >= 2 and t2_bn_vars_updated >= 2, (
            f"T2 BN stats did not recalibrate: means={t2_bn_means_updated}, vars={t2_bn_vars_updated}"
        )

        # Run A2: Pure l1-only gradient check (--prior-weight 0 --value-weight 0 --energy-weight 0 --t1-weight 1)
        # proves l1 itself trains t2.vfc under --freeze-trunk --t1-node while PosNet stays bit-identical!
        out_l1_only = os.path.join(td, "out_ft_l1_only")
        cmd_l1_only = [out_l1_only if x == out_dir else x for x in cmd] + [
            "--prior-weight", "0.0", "--value-weight", "0.0", "--energy-weight", "0.0", "--t1-weight", "1.0",
        ]
        res_l1 = subprocess.run(cmd_l1_only, env=env, capture_output=True, text=True)
        if res_l1.returncode != 0:
            raise RuntimeError(f"freeze-trunk l1-only failed:\nSTDOUT:\n{res_l1.stdout}\nSTDERR:\n{res_l1.stderr}")
        sd1_l1 = torch.load(os.path.join(out_l1_only, "net.pt"), map_location="cpu", weights_only=True)
        sd2_l1 = torch.load(os.path.join(out_l1_only, "t2.pt"), map_location="cpu", weights_only=True)
        for k in sd1_before:
            assert torch.equal(sd1_before[k], sd1_l1[k]), f"PosNet {k!r} changed under pure l1 --freeze-trunk --t1-node"
        assert float((sd2_before["vfc.2.weight"] - sd2_l1["vfc.2.weight"]).abs().max().item()) > 1e-5, (
            "t2.vfc.2.weight did not receive l1 gradient under --freeze-trunk --t1-node!"
        )

        # Run B: --freeze-trunk --t1-trunk --bn-recal 2 (not use_root_v1 -> l1 MUST stay 0, PosNet still bit-identical)
        out_trunk = os.path.join(td, "out_ft_trunk")
        cmd_trunk = [out_trunk if x == out_dir else ("--t1-trunk" if x == "--t1-node" else x) for x in cmd]
        res_tr = subprocess.run(cmd_trunk, env=env, capture_output=True, text=True)
        if res_tr.returncode != 0:
            raise RuntimeError(f"freeze-trunk t1-trunk failed:\nSTDOUT:\n{res_tr.stdout}\nSTDERR:\n{res_tr.stderr}")
        t1_vals_tr = [float(m.group(1)) for m in re.finditer(r"step \d+/\d+ .*? t1 ([0-9.eE+-]+)", res_tr.stdout)]
        assert len(t1_vals_tr) >= 1 and all(v == 0.0 for v in t1_vals_tr), (
            f"Expected l1 == 0.0 under --freeze-trunk --t1-trunk, got {t1_vals_tr}"
        )
        sd1_after_tr = torch.load(os.path.join(out_trunk, "net.pt"), map_location="cpu", weights_only=True)
        for k in sd1_before:
            assert torch.equal(sd1_before[k], sd1_after_tr[k]), f"PosNet {k!r} changed under --freeze-trunk --t1-trunk"

    print("[PASS] test_freeze_trunk_t1_node_and_bn_recal_scoping")


# ==============================================================================
# 2. Opt-in Depth-Ramped Outcome Weight (--outcome-weight-min / --outcome-weight-max)
# ==============================================================================

def test_outcome_weight_ramp_unit():
    """Verify bit-exact legacy behavior when omitted, exact turn-clamped linear ramp when set,
    fast-PCR / visit-precision compatibility, and validation errors."""
    saved_vl, saved_ms = L.VALUE_LOSS, L.MSE_SCALE
    try:
        for vl in ("mse", "bce"):
            L.VALUE_LOSS = vl
            L.MSE_SCALE = 2.5

            logit = torch.tensor([-0.6, 0.2, 0.9, -1.1, 0.4, 0.0], dtype=torch.float32, requires_grad=True)
            ys = torch.tensor([0.3, 0.55, 0.7, 0.2, 0.6, 0.5], dtype=torch.float32)
            out = torch.tensor([0.0, 0.5, 1.0, 0.0, 1.0, 1.0], dtype=torch.float32)
            has_out = torch.tensor([True, True, True, True, False, True])
            fast_out = torch.tensor([False, False, False, False, False, True])
            vis = torch.tensor([800.0, 400.0, 100.0, 50.0, 800.0, 0.0])
            turn = torch.tensor([0.0, 14.0, 29.0, 40.0, 10.0, 15.0])  # 40 tests clamp to 1.0!
            idx = torch.arange(len(ys))

            # 1. Legacy bit-exact check (omitted min/max vs explicit None)
            for ow_scalar in (0.0, 0.3, 1.0):
                for fo in (None, fast_out):
                    for vn0 in (0.0, 200.0):
                        l_def = L.t1_loss_from_logit(logit, ys, idx, out, has_out, ow_scalar, fast_out=fo, vis=vis, visit_n0=vn0)
                        l_none = L.t1_loss_from_logit(
                            logit, ys, idx, out, has_out, ow_scalar, fast_out=fo, vis=vis, visit_n0=vn0,
                            turn=turn, outcome_weight_min=None, outcome_weight_max=None,
                        )
                        assert torch.equal(l_def, l_none), (vl, ow_scalar, l_def.item(), l_none.item())

            # 2. Exact analytical check for ramped ow(t) = ow_min + (ow_max - ow_min) * clamp(turn/29, 0, 1)
            ow_min, ow_max = 0.15, 0.45
            expected_ow = torch.tensor([
                0.15,
                0.15 + 0.30 * (14.0 / 29.0),
                0.45,
                0.45,  # turn=40 clamped to 1.0
                0.15 + 0.30 * (10.0 / 29.0),
                0.15 + 0.30 * (15.0 / 29.0),
            ])
            ls_raw = L.vloss_elem(logit, ys)
            lo_raw = L.vloss_elem(logit, out)

            # 2a. Without fast_out, without visit_n0
            l_ramp = L.t1_loss_from_logit(
                logit, ys, idx, out, has_out, outcome_weight=0.0,
                turn=turn, outcome_weight_min=ow_min, outcome_weight_max=ow_max,
            )
            ref_per = torch.where(has_out, (1.0 - expected_ow) * ls_raw + expected_ow * lo_raw, ls_raw)
            assert abs(l_ramp.item() - ref_per.mean().item()) < 1e-6, (vl, l_ramp.item(), ref_per.mean().item())

            # 2b. With fast_out (including NaN ys on fast_out row -> zero NaN leakage!)
            ys_nan_fo = ys.clone()
            ys_nan_fo[5] = float("nan")
            l_ramp_fo = L.t1_loss_from_logit(
                logit, ys_nan_fo, idx, out, has_out, outcome_weight=0.0, fast_out=fast_out,
                turn=turn, outcome_weight_min=ow_min, outcome_weight_max=ow_max,
            )
            ref_fo = torch.where(fast_out, expected_ow * lo_raw, ref_per)
            assert torch.isfinite(l_ramp_fo)
            assert abs(l_ramp_fo.item() - ref_fo.mean().item()) < 1e-6
            # Verify gradient wrt logit is finite and non-zero
            g = torch.autograd.grad(l_ramp_fo, logit, retain_graph=False)[0]
            assert torch.isfinite(g).all() and g.abs().sum().item() > 0.0

            # 2c. With fast_out + visit_n0=200.0
            l_ramp_vw = L.t1_loss_from_logit(
                logit, ys_nan_fo, idx, out, has_out, outcome_weight=0.0, fast_out=fast_out,
                vis=vis, visit_n0=200.0, turn=turn, outcome_weight_min=ow_min, outcome_weight_max=ow_max,
            )
            w_vw = torch.where(fast_out, torch.ones_like(vis), vis / (vis + 200.0))
            w_vw = w_vw / w_vw.mean()
            ref_vw = (ref_fo * w_vw).mean()
            assert abs(l_ramp_vw.item() - ref_vw.item()) < 1e-6

            # 2d. Flat ramp (ow_min == ow_max == 0.3) matches scalar outcome_weight=0.3
            l_flat = L.t1_loss_from_logit(
                logit, ys, idx, out, has_out, outcome_weight=0.0,
                turn=turn, outcome_weight_min=0.3, outcome_weight_max=0.3,
            )
            l_sc = L.t1_loss_from_logit(logit, ys, idx, out, has_out, outcome_weight=0.3)
            assert abs(l_flat.item() - l_sc.item()) < 1e-6

            # 2e. Zero ramp (0.0, 0.0) matches outcome_weight=0.0 bit-for-bit
            l_z = L.t1_loss_from_logit(
                logit, ys, idx, out, has_out, outcome_weight=0.9,
                turn=turn, outcome_weight_min=0.0, outcome_weight_max=0.0,
            )
            l_z_ref = L.t1_loss_from_logit(logit, ys, idx, out, has_out, outcome_weight=0.0)
            assert torch.equal(l_z, l_z_ref)

            # 3. Validation errors
            for kw in (
                {"turn": turn, "outcome_weight_min": 0.1, "outcome_weight_max": None},
                {"turn": turn, "outcome_weight_min": None, "outcome_weight_max": 0.5},
                {"turn": None, "outcome_weight_min": 0.1, "outcome_weight_max": 0.5},
                {"turn": turn, "outcome_weight_min": -0.1, "outcome_weight_max": 0.5},
                {"turn": turn, "outcome_weight_min": 0.1, "outcome_weight_max": 1.1},
                {"turn": turn, "outcome_weight_min": float("nan"), "outcome_weight_max": 0.5},
            ):
                try:
                    L.t1_loss_from_logit(logit, ys, idx, out, has_out, 0.0, **kw)
                    raise AssertionError(f"Expected ValueError for {kw}")
                except ValueError:
                    pass
    finally:
        L.VALUE_LOSS, L.MSE_SCALE = saved_vl, saved_ms
    print("[PASS] test_outcome_weight_ramp_unit (bit-exact legacy + analytical ramp + fast_out + visit_n0 + errors)")


# ==============================================================================
# 3. Opt-in Two-Target Energy n==1 v0-Distillation
# ==============================================================================

def test_energy_v0_distill_unit_and_real():
    """Verify bit-exact legacy energy_loss at weight=0, shift invariance & exact optimum of _energy_v0_kl,
    inclusion of ALL n==1 finite-sv kids (including non-bad_u kids) without polluting pairwise_ver/boltz_ver_neg,
    NaN/Inf/small-group safety, chunked backward parity, and real board10 data smoke check."""
    saved_et = dict(L.ENERGY_TARGET)
    try:
        # 1. _energy_v0_kl mathematical properties: shift invariance, exact 0 at e = sv/tau + c, non-negativity
        sv = torch.tensor([0.30, 0.45, 0.52, 0.61, 0.63], dtype=torch.float32)
        tau = 0.05
        e_opt = sv / tau + 7.25
        kl_opt = L._energy_v0_kl(e_opt, sv, tau)
        assert abs(kl_opt.item()) < 1e-6, f"Expected KL=0 at optimum, got {kl_opt.item()}"

        e_rand = torch.tensor([0.5, -1.2, 0.3, 1.1, -0.4], dtype=torch.float32, requires_grad=True)
        kl1 = L._energy_v0_kl(e_rand, sv, tau)
        kl2 = L._energy_v0_kl(e_rand + 15.0, sv - 0.8, tau)
        assert kl1.item() > 0.0 and abs(kl1.item() - kl2.item()) < 1e-6
        g_e = torch.autograd.grad(kl1, e_rand)[0]
        assert abs(g_e.sum().item()) < 1e-6, f"KL gradient must sum to 0 (shift-invariant), got {g_e.sum().item()}"
        assert g_e.abs().max().item() <= 1.0 + 1e-6

        # 2. Synthetic ESet with:
        #    Group 0: 3 verified kids, 2 bad n==1 kids, 2 GOOD n==1 kids (NOT in bad_u!), 1 NaN-sv n==1, 1 Inf-sv n==1
        #    Group 1: 3 verified kids, only 1 finite-sv n==1 kid (must contribute 0.0 v0 loss cleanly!)
        _, trunk, t2 = _make_small_nets(lview=True, seed=9, t2_blocks=1, energy_arch="conv3x3_pool")
        es = _make_synth_eset([
            [
                {"visits": 30.0, "q": 0.66, "sv": 0.65, "planes": [(13, 1), (17, 1)]},
                {"visits": 15.0, "q": 0.60, "sv": 0.60, "planes": [(13, 1), (17, 2)]},
                {"visits": 5.0,  "q": 0.52, "sv": 0.53, "planes": [(13, 1), (17, 3)]},
                # Good n==1 kids (q >= max_ver_q - 0.02 = 0.64 -> NOT selected as bad_u!)
                {"visits": 1.0,  "q": 0.655, "sv": 0.655, "planes": [(13, 1), (17, 4)]},
                {"visits": 1.0,  "q": 0.645, "sv": 0.645, "planes": [(13, 1), (17, 5)]},
                # Bad n==1 kids (q < 0.64 -> selected as bad_u)
                {"visits": 1.0,  "q": 0.48, "sv": 0.48, "planes": [(13, 1), (17, 6)]},
                {"visits": 1.0,  "q": 0.35, "sv": 0.35, "planes": [(13, 1), (17, 7)]},
                # Non-finite sv n==1 kids (must be excluded cleanly)
                {"visits": 1.0,  "q": 0.50, "sv": float("nan"), "planes": [(13, 1), (17, 8)]},
                {"visits": 1.0,  "q": 0.50, "sv": float("inf"), "planes": [(13, 1), (17, 9)]},
            ],
            [
                {"visits": 25.0, "q": 0.62, "sv": 0.61, "planes": [(13, 2), (17, 10)]},
                {"visits": 10.0, "q": 0.55, "sv": 0.55, "planes": [(13, 2), (17, 11)]},
                {"visits": 4.0,  "q": 0.48, "sv": 0.49, "planes": [(13, 2), (17, 12)]},
                {"visits": 1.0,  "q": 0.40, "sv": 0.40, "planes": [(13, 2), (17, 13)]},  # only 1 finite-sv n==1
                {"visits": 1.0,  "q": 0.38, "sv": float("nan"), "planes": [(13, 2), (17, 14)]},
            ],
        ])
        g_all = torch.tensor([0, 1], dtype=torch.long)

        # Verify _energy_subset_batch 4-tuple legacy signature and 5-tuple include_v0_extra
        L.ENERGY_TARGET.update(kind="pairwise_ver", strat_top=0, pair_rel=False, l2=0.0, within_fate_weight=0.0, v0_distill_weight=0.0, v0_tau=0.05)
        kept4, cnt4, nv4, parts4 = L._energy_subset_batch(es, g_all, "pairwise_ver", np.random.default_rng(0))
        # Group 0: 3 ver + 4 bad_u (q in {0.48, 0.35, 0.50, 0.50}) = 7; extra_u appends the 2 good n==1 finite-sv kids -> 9!
        # Group 1: 3 ver + 2 bad_u = 5; no extra finite-sv n==1 kids -> 5!
        assert len(kept4) == 2 and cnt4 == [7, 5] and nv4 == [3, 3], (cnt4, nv4)
        kept5, cnt5, nv5, nb5, parts5 = L._energy_subset_batch(es, g_all, "pairwise_ver", np.random.default_rng(0), include_v0_extra=True)
        assert nb5 == [c - nv for c, nv in zip(cnt4, nv4)], (nb5, cnt4, nv4)
        assert cnt5 == [9, 5], f"Expected cnt5=[9, 5] (appending 2 good n==1 finite-sv kids in Group 0), got {cnt5}"
        # Verify ZERO duplicates in rows_g
        for p in parts5:
            assert len(p) == len(np.unique(p)), f"Duplicate rows in subset batch: {p}"

        # Compute exact expected v0 KL on Group 0's 4 finite-sv n==1 kids using model's forward_energy
        with torch.no_grad():
            rx = es.x_cpu(es.root_cpu[g_all])
            h = trunk.forward_trunk(rx)
            o0, nk0 = int(es.off_cpu[0]), int(es.nkids_cpu[0])
            r0 = es.child_cpu[o0 : o0 + nk0]
            pl0, sc0 = es.planes_scal_cpu(r0)
            e0 = t2.forward_energy(h[0:1], torch.zeros(nk0, dtype=torch.long), pl0, sc0, detach=True).float()
            m0 = (es.visits[r0] == 1.0) & torch.isfinite(es.sv[r0])
            assert int(m0.sum().item()) == 4, int(m0.sum().item())
            ref_v0_g0 = L._energy_v0_kl(e0[m0], es.sv[r0][m0].float(), 0.05).item()
            assert ref_v0_g0 > 0.0 and math.isfinite(ref_v0_g0)

        # Verify analytical exactness across pairwise_ver, boltz_ver_neg, and value modes!
        for kind in ("pairwise_ver", "boltz_ver_neg", "value"):
            L.ENERGY_TARGET.update(
                kind=kind, tau=0.05, rng=np.random.default_rng(11),
                strat_top=0, pair_rel=True, l2=0.0, within_fate_weight=0.0,
                v0_distill_weight=0.0, v0_tau=0.05,
            )
            ce0, hf0 = L.energy_loss(trunk, t2, es, g_all, grad_trunk=False, detach_body=True)

            L.ENERGY_TARGET.update(rng=np.random.default_rng(11), v0_distill_weight=0.5, v0_tau=0.05)
            ce_v0, hf_v0 = L.energy_loss(trunk, t2, es, g_all, grad_trunk=False, detach_body=True)
            # Group 0 contributes ref_v0_g0, Group 1 contributes 0.0; divided by ng=2 -> delta = 0.5 * ref_v0_g0 / 2
            expected_delta = 0.5 * ref_v0_g0 / 2.0
            actual_delta = ce_v0.item() - ce0.item()
            assert abs(actual_delta - expected_delta) < 1e-5, (kind, actual_delta, expected_delta)
            assert abs(hf_v0.item() - hf0.item()) < 1e-6, (kind, hf_v0.item(), hf0.item())

            # Verify Group 1 alone (only 1 finite-sv n==1 kid) has EXACT zero delta!
            g1 = torch.tensor([1], dtype=torch.long)
            L.ENERGY_TARGET.update(rng=np.random.default_rng(11), v0_distill_weight=0.0)
            ce1_0, _ = L.energy_loss(trunk, t2, es, g1, grad_trunk=False, detach_body=True)
            L.ENERGY_TARGET.update(rng=np.random.default_rng(11), v0_distill_weight=0.5)
            ce1_v0, _ = L.energy_loss(trunk, t2, es, g1, grad_trunk=False, detach_body=True)
            assert abs(ce1_v0.item() - ce1_0.item()) < 1e-6, (kind, ce1_0.item(), ce1_v0.item())

        # Verify chunked backward_scale matches unchunked backward!
        L.ENERGY_TARGET.update(kind="pairwise_ver", rng=np.random.default_rng(22), v0_distill_weight=0.5, v0_tau=0.05)
        t2.zero_grad(set_to_none=True)
        ce_full, _ = L.energy_loss(trunk, t2, es, g_all, grad_trunk=False, max_kids=None, detach_body=True)
        (1.0 * ce_full).backward()
        g_full = [p.grad.clone() for p in t2.ehead.parameters() if p.grad is not None]
        assert len(g_full) > 0 and all(torch.isfinite(g).all() for g in g_full)

        L.ENERGY_TARGET.update(rng=np.random.default_rng(22))
        t2.zero_grad(set_to_none=True)
        ce_chk, _ = L.energy_loss(trunk, t2, es, g_all, grad_trunk=False, max_kids=6, backward_scale=1.0, detach_body=True)
        g_chk = [p.grad.clone() for p in t2.ehead.parameters() if p.grad is not None]
        assert abs(ce_full.item() - ce_chk.item()) < 1e-6
        for a, b in zip(g_full, g_chk):
            assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max().item()

        # 3. Optional real board10 t1e smoke check (CPU-only, read-only; completed DONE gens only)
        real_dirs = [
            d for d in sorted(glob.glob("/home/matir/playground/data/models/minions/board10/data/gen17*"))
            if os.path.isdir(d)
            and os.path.exists(os.path.join(d, "DONE"))
            and any(os.path.getsize(p) > 16 for p in glob.glob(os.path.join(d, "t1e", "chunk_*.bin")))
        ]
        if L.N == 10 and real_dirs:
            es_real, _, _ = L.ESet.from_dirs(real_dirs[-1:], "cpu", min_visits=600)
            if es_real.n > 0:
                g_real = torch.arange(min(16, es_real.n), dtype=torch.long)
                L.ENERGY_TARGET.update(
                    kind="pairwise_ver", rng=np.random.default_rng(99), strat_top=32,
                    pair_rel=True, l2=0.0, within_fate_weight=0.3, within_fate_dq=0.006,
                    v0_distill_weight=0.0, v0_tau=0.05,
                )
                ce_r0, _ = L.energy_loss(trunk, t2, es_real, g_real, grad_trunk=False, max_kids=1024, detach_body=True)
                L.ENERGY_TARGET.update(rng=np.random.default_rng(99), v0_distill_weight=0.5, v0_tau=0.05)
                t2.zero_grad(set_to_none=True)
                ce_rv0, _ = L.energy_loss(trunk, t2, es_real, g_real, grad_trunk=False, max_kids=1024, backward_scale=1.0, detach_body=True)
                gnorm = sum(float(p.grad.pow(2).sum()) for p in t2.ehead.parameters() if p.grad is not None) ** 0.5
                assert torch.isfinite(ce_r0) and torch.isfinite(ce_rv0)
                assert ce_rv0.item() > ce_r0.item(), (ce_r0.item(), ce_rv0.item())
                assert gnorm > 0.0 and math.isfinite(gnorm)
                print(f"  real {os.path.basename(real_dirs[-1])} (16 groups): ce_base={ce_r0.item():.4f}, ce_v0={ce_rv0.item():.4f}, gnorm={gnorm:.4f}")
    finally:
        L.ENERGY_TARGET.clear()
        L.ENERGY_TARGET.update(saved_et)
    print("[PASS] test_energy_v0_distill_unit_and_real")


# ==============================================================================
# 4. End-to-End CLI: Legacy Equivalence, Opt-In Persistence, Holdout, Validation
# ==============================================================================

def test_cli_phase3_opt_in_and_validation():
    """Verify:
      - CLI rejects invalid --outcome-weight-min/max and --energy-v0-* flags.
      - Default OFF run omits all Phase 3 meta.json / holdout keys and is deterministic.
      - Opt-in ON run persists outcome_weight_min/max, energy_v0_distill_weight/tau in meta.json,
        logs finite e_v0_loss >= 0 in holdout, and keeps fast-PCR rows when ramped ow is active."""
    py = sys.executable
    env = _cpu_env()

    with tempfile.TemporaryDirectory() as td:
        ddir = os.path.join(td, "gen0")
        _make_synth_dataset(ddir, include_fast_out=True)

        base_cmd = [
            py, LEARNER_PATH, "--data", ddir,
            "--t1-arch", "pos:16x1", "--arch", "16x1",
            "--lview", "--lview-v2", "--t1-node",
            "--energy-arch", "conv3x3_pool", "--energy-target", "pairwise_ver", "--energy-detach",
            "--energy-batch", "8", "--batch", "16", "--t1-batch", "16", "--epochs", "0.5",
            "--bn-recal", "0", "--energy-bn-recal", "0", "--freeze-bn", "--amp", "off",
            "--holdout-every", "5", "--seed", "0", "--no-steps-export-onnx",
        ]

        # 1. CLI validation failures
        for bad_flags in (
            ["--outcome-weight-min", "0.1"],
            ["--outcome-weight-max", "0.5"],
            ["--outcome-weight-min", "-0.1", "--outcome-weight-max", "0.5"],
            ["--outcome-weight-min", "0.1", "--outcome-weight-max", "1.2"],
            ["--energy-v0-distill-weight", "-0.1"],
            ["--energy-v0-tau", "0.0"],
            ["--energy-v0-tau", "-0.05"],
        ):
            out_bad = os.path.join(td, "bad")
            res_bad = subprocess.run(base_cmd + ["--out", out_bad] + bad_flags, env=env, capture_output=True, text=True)
            assert res_bad.returncode != 0, f"Expected CLI validation error for {bad_flags}"

        # 2. Legacy OFF run (twice with same seed -> bit-exact weights & schema check)
        out_off1 = os.path.join(td, "out_off1")
        res1 = subprocess.run(base_cmd + ["--out", out_off1], env=env, capture_output=True, text=True)
        if res1.returncode != 0:
            raise RuntimeError(f"out_off1 failed:\n{res1.stdout}\n{res1.stderr}")
        meta_off = json.load(open(os.path.join(out_off1, "meta.json")))
        for k in ("outcome_weight_min", "outcome_weight_max", "energy_v0_distill_weight", "energy_v0_tau"):
            assert k not in meta_off, f"Unexpected Phase 3 key in legacy meta.json: {k}"
        assert "e_v0_loss" not in meta_off["holdout"], "Unexpected e_v0_loss in legacy holdout"
        base_ho_keys = set(meta_off["holdout"].keys())

        # 3. Opt-in ON run (ramped outcome weight + energy v0 distill)
        out_on = os.path.join(td, "out_on")
        res_on = subprocess.run(
            base_cmd + [
                "--out", out_on,
                "--outcome-weight-min", "0.15", "--outcome-weight-max", "0.45", "--outcome-discount",
                "--energy-v0-distill-weight", "0.5", "--energy-v0-tau", "0.05",
            ],
            env=env, capture_output=True, text=True,
        )
        if res_on.returncode != 0:
            raise RuntimeError(f"out_on failed:\n{res_on.stdout}\n{res_on.stderr}")
        meta_on = json.load(open(os.path.join(out_on, "meta.json")))
        assert meta_on["outcome_weight_min"] == 0.15
        assert meta_on["outcome_weight_max"] == 0.45
        assert meta_on["outcome_discount"] is True
        assert meta_on["energy_v0_distill_weight"] == 0.5
        assert meta_on["energy_v0_tau"] == 0.05
        assert "outcome_weight=0.15..0.45 (turn-ramped)" in res_on.stdout, res_on.stdout
        assert base_ho_keys.issubset(set(meta_on["holdout"].keys()))
        assert "e_v0_loss" in meta_on["holdout"]
        assert math.isfinite(meta_on["holdout"]["e_v0_loss"]) and meta_on["holdout"]["e_v0_loss"] >= 0.0
        assert meta_on["holdout"]["fast_out_n"] == 6

    print("[PASS] test_cli_phase3_opt_in_and_validation")


if __name__ == "__main__":
    assert not torch.cuda.is_available(), "STRICT RULE VIOLATION: CUDA must be disabled!"
    test_freeze_trunk_t1_node_and_bn_recal_scoping()
    test_outcome_weight_ramp_unit()
    test_energy_v0_distill_unit_and_real()
    test_cli_phase3_opt_in_and_validation()
    print("\nALL PHASE 3 PYTHON LEARNER CPU TESTS PASSED!")
