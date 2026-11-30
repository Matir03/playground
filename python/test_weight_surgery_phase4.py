"""CPU-only verification suite for Phase 4 weight surgery (`weight_surgery_phase4.py`)
and learner upgrades (`--bn-momentum`, `--fixed-holdout-dir` in `minions_lattice_learner.py`).

Tests:
  1. Surgery A exact affine BN folding (stale BNs, nbt=0 uncalibrated blocks, dead var==0 channel clamp).
  2. Surgery B exact Net2WiderNet twin detection + full antithetic (+d/-d) + scale gauge + 10-step cosine drop
     vs stuck un-surgeried twin baseline.
  3. End-to-end `weight_surgery_phase4.py` CLI + CPU ONNXRuntime `tier1.onnx` / `tier2.onnx` verification.
  4. `minions_lattice_learner.py` `--bn-momentum` and `--fixed-holdout-dir` CLI tests (validation, legacy
     meta.json compatibility, `--freeze-bn` interaction, bit-exact zero training leakage from fixed holdout).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`).
"""

import copy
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L  # noqa: E402
import minions_steps_learner as SL  # noqa: E402
import weight_surgery_phase4 as WS  # noqa: E402


LEARNER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minions_lattice_learner.py")
SURGERY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weight_surgery_phase4.py")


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


def _make_synth_dataset(ddir, n_t1=64, n_t2=64, n_e_groups=12, seed=0):
    """Write a valid synthetic dataset dir with `t1/`, `t2/`, and `t1e/` chunks."""
    rng = np.random.default_rng(seed)

    # T1
    r1 = np.zeros(n_t1, dtype=SL.REC_DTYPE)
    r1["n_active"] = 4
    r1["stage"] = 0
    r1["visits"] = 800
    r1["target"] = rng.uniform(0.2, 0.8, size=n_t1).astype(np.float32)
    r1["turn"] = rng.integers(0, 25, size=n_t1).astype(np.uint16)
    for i in range(n_t1):
        c = int((i % 3) + 1)
        delta = max(0, 29 - int(r1["turn"][i]))
        r1["outcome"][i] = np.uint16(c | (delta << 2))
        cells = rng.choice(L.CELLS, size=4, replace=False)
        r1["active"][i, 0] = cells[0]
        r1["active"][i, 1] = 2 * L.CELLS + cells[1]
        r1["active"][i, 2] = 6 * L.CELLS + cells[2]
        r1["active"][i, 3] = 8 * L.CELLS + cells[3]
        r1["scalars"][i, 0] = float(rng.uniform(0.1, 1.0))
        r1["scalars"][i, 1] = float(rng.uniform(0.1, 1.0))
        r1["scalars"][i, 12] = float((30 - int(r1["turn"][i])) / 30.0)
    _write_chunk(os.path.join(ddir, "t1", "chunk_0000.bin"), b"MSTP", r1)

    # T2
    recs = np.zeros(n_t2, dtype=L.T2_DTYPE)
    kids_per = 4
    kids = np.zeros(n_t2 * kids_per, dtype=L.KID_DTYPE)
    for i in range(n_t2):
        recs["rn"][i] = 3
        recs["nn"][i] = 4
        recs["stage"][i] = i % 3
        recs["kids"][i] = kids_per
        recs["turn"][i] = int(rng.integers(0, 25))
        recs["n"][i] = 40
        recs["q"][i] = float(rng.uniform(0.25, 0.75))
        cells = rng.choice(L.CELLS, size=4, replace=False)
        recs["ract"][i, :3] = [cells[0], 2 * L.CELLS + cells[1], 6 * L.CELLS + cells[2]]
        recs["nact"][i, :4] = [cells[0], 2 * L.CELLS + cells[1], 6 * L.CELLS + cells[2], 14 * L.CELLS + cells[3]]
        recs["rscal"][i, 0] = float(rng.uniform(0.1, 1.0))
        recs["nscal"][i, 0] = recs["rscal"][i, 0]
        for k in range(kids_per):
            kk = i * kids_per + k
            kids["cell"][kk] = int(cells[k % 2])
            kids["slot"][kk] = int(k % L.LV_SLOTS)
            kids["n"][kk] = int(rng.integers(1, 20))
            kids["q"][kk] = float(rng.uniform(0.2, 0.8))
    _write_chunk(os.path.join(ddir, "t2", "chunk_0000.bin"), b"MLT2", recs)
    _write_chunk(os.path.join(ddir, "t2", "chunk_0000.kids"), b"MLTK", kids)

    # T1E
    erows = []
    for g in range(n_e_groups):
        root = np.zeros(1, dtype=L.E_DTYPE)
        root["kind"][0] = 0
        root["n_active"][0] = 2
        root["visits"][0] = 800.0
        root["q"][0] = 0.5
        root["sv"][0] = np.nan
        root["prior"][0] = 1.0
        root["active"][0, 0] = (g * 7) % L.CELLS
        root["active"][0, 1] = 6 * L.CELLS + ((g * 11 + 3) % L.CELLS)
        root["scalars"][0, 0] = 0.4
        erows.append(root)
        for k in range(6):
            ch = np.zeros(1, dtype=L.E_DTYPE)
            ch["kind"][0] = 1
            ch["n_active"][0] = 3
            ch["visits"][0] = float(max(1, 20 - 3 * k))
            ch["q"][0] = float(0.65 - 0.05 * k)
            ch["sv"][0] = float(0.60 - 0.04 * k)
            ch["prior"][0] = 0.1
            ch["active"][0, 0] = (g * 7) % L.CELLS
            ch["active"][0, 1] = 6 * L.CELLS + ((g * 11 + 3) % L.CELLS)
            ch["active"][0, 2] = 17 * L.CELLS + ((g * 5 + k) % L.CELLS)
            ch["scalars"][0, 0] = 0.3
            erows.append(ch)
    e_arr = np.concatenate(erows)
    _write_chunk(os.path.join(ddir, "t1e", "chunk_0000.bin"), b"MLTE", e_arr)


def _widen_t2_exact_net2wider(t2_small, c_new, blocks_new, seed=123):
    """Build an exact Net2WiderNet widened T2Net (`c_old -> c_new`, `blocks_old -> blocks_new`).

    Every widened residual channel `j >= c_old` is an exact clone of `res_map[j - c_old]`,
    each block's internal hidden channel `j >= c_old` is an exact clone of `mid_map[bi][j - c_old]`,
    outgoing columns are split 50/50 so outputs match `t2_small` identically, and new depth blocks
    have zero-init `b2.weight/bias` and `nbt=0` (`rm=0, rv=1`).
    """
    c_old = t2_small.inp[0].out_channels
    b_old = len(t2_small.blocks)
    c_trunk = t2_small.inp[0].in_channels - SL.SPARSE_PLANES - SL.N_SCALARS
    assert c_new > c_old and blocks_new >= b_old
    n_add = c_new - c_old
    rng = np.random.default_rng(seed)

    torch.manual_seed(seed + 1)
    t2_wide = L.T2Net(
        c_trunk,
        c_new,
        blocks_new,
        lview=t2_small.lview,
        energy_arch=t2_small.energy_arch,
        kid_move_gather=(t2_small.move_gather is not None),
    )

    res_src = rng.choice(c_old, size=n_add, replace=False).tolist()
    mid_srcs = [rng.choice(c_old, size=n_add, replace=False).tolist() for _ in range(b_old)]

    def _copy_bn_out(dst_bn, src_bn, src_map):
        dst_bn.weight[:c_old].copy_(src_bn.weight)
        dst_bn.bias[:c_old].copy_(src_bn.bias)
        dst_bn.running_mean[:c_old].copy_(src_bn.running_mean)
        dst_bn.running_var[:c_old].copy_(src_bn.running_var)
        for k, i in enumerate(src_map):
            j = c_old + k
            dst_bn.weight[j].copy_(src_bn.weight[i])
            dst_bn.bias[j].copy_(src_bn.bias[i])
            dst_bn.running_mean[j].copy_(src_bn.running_mean[i])
            dst_bn.running_var[j].copy_(src_bn.running_var[i])
        dst_bn.num_batches_tracked.copy_(src_bn.num_batches_tracked)

    def _widen_conv_in(dst_w, src_w, in_map):
        # src_w: [out_old, c_old, ...]; dst_w: [out_old, c_new, ...]
        dst_w[:, :c_old].copy_(src_w)
        for k, i in enumerate(in_map):
            j = c_old + k
            dst_w[:, i].mul_(0.5)
            dst_w[:, j].copy_(dst_w[:, i])

    def _widen_conv_both(dst_w, src_w, out_map, in_map):
        tmp = torch.zeros(c_old, c_new, *src_w.shape[2:], dtype=src_w.dtype)
        _widen_conv_in(tmp, src_w, in_map)
        dst_w[:c_old].copy_(tmp)
        for k, i in enumerate(out_map):
            dst_w[c_old + k].copy_(tmp[i])

    with torch.no_grad():
        # inp
        t2_wide.inp[0].weight[:c_old].copy_(t2_small.inp[0].weight)
        for k, i in enumerate(res_src):
            t2_wide.inp[0].weight[c_old + k].copy_(t2_small.inp[0].weight[i])
        _copy_bn_out(t2_wide.inp[1], t2_small.inp[1], res_src)

        # existing blocks
        for bi in range(b_old):
            bs = t2_small.blocks[bi]
            bw = t2_wide.blocks[bi]
            _widen_conv_both(bw.c1.weight, bs.c1.weight, mid_srcs[bi], res_src)
            _copy_bn_out(bw.b1, bs.b1, mid_srcs[bi])
            _widen_conv_both(bw.c2.weight, bs.c2.weight, res_src, mid_srcs[bi])
            _copy_bn_out(bw.b2, bs.b2, res_src)
            if bw.gp is not None:
                bw.gp.weight.zero_()
                bw.gp.bias.zero_()
            if bw.se is not None:
                bw.se.weight.zero_()
                bw.se.bias.zero_()

        # new depth blocks (zero-init b2, uncalibrated nbt=0)
        for bi in range(b_old, blocks_new):
            bw = t2_wide.blocks[bi]
            bw.b2.weight.zero_()
            bw.b2.bias.zero_()
            bw.b1.num_batches_tracked.zero_()
            bw.b2.num_batches_tracked.zero_()

        # heads
        _widen_conv_in(t2_wide.kid.weight, t2_small.kid.weight, res_src)
        t2_wide.kid.bias.copy_(t2_small.kid.bias)
        _widen_conv_in(t2_wide.vconv[0].weight, t2_small.vconv[0].weight, res_src)
        t2_wide.vconv[1].load_state_dict(t2_small.vconv[1].state_dict())
        t2_wide.vfc.load_state_dict(t2_small.vfc.state_dict())
        if t2_wide.move_gather is not None:
            _widen_conv_in(t2_wide.move_gather.q.weight, t2_small.move_gather.q.weight, res_src)
            _widen_conv_in(t2_wide.move_gather.k.weight, t2_small.move_gather.k.weight, res_src)
        if t2_wide.lview:
            _widen_conv_in(t2_wide.ehead.c3[0].weight, t2_small.ehead.c3[0].weight, res_src)
            t2_wide.ehead.c3[1].load_state_dict(t2_small.ehead.c3[1].state_dict())
            t2_wide.ehead.sp.load_state_dict(t2_small.ehead.sp.state_dict())
            t2_wide.ehead.mlp.load_state_dict(t2_small.ehead.mlp.state_dict())

    t2_wide.eval()
    return t2_wide, sorted((i, c_old + k) for k, i in enumerate(res_src)), mid_srcs


def test_surgery_a_exact_bn_folding_unit():
    SL.GPOOL = True
    SL.GPOOL_SE = True
    SL.NORM = "bn"
    torch.manual_seed(7)
    net1 = L.build_t1("pos:16x2")
    trunk = L.Trunk(net1, update_unused_head_bn=False).eval()
    t2 = L.T2Net(16, 16, 3, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True).eval()

    with torch.no_grad():
        # Deliberately corrupt net1 BN stats (100x stale) + create 1 dead channel (var_true == 0)
        net1.blocks[1].c2.weight[0].zero_()
        for name, m in net1.named_modules():
            if isinstance(m, WS.BN_TYPES):
                m.running_mean.fill_(0.75)
                m.running_var.fill_(25.0)
                m.num_batches_tracked.fill_(600)
        # Deliberately leave t2.blocks.2 uncalibrated (nbt=0, rm=0, rv=1) and t2.blocks.0..1 stale
        for name, m in t2.named_modules():
            if isinstance(m, WS.BN_TYPES):
                if name.startswith("blocks.2."):
                    m.running_mean.zero_()
                    m.running_var.fill_(1.0)
                    m.num_batches_tracked.zero_()
                else:
                    m.running_mean.fill_(-0.4)
                    m.running_var.fill_(9.0)
                    m.num_batches_tracked.fill_(600)

    with tempfile.TemporaryDirectory() as td:
        _make_synth_dataset(td, n_t1=64, n_t2=64, n_e_groups=10, seed=1)
        data = WS.sample_real_data([td], t1_samples=48, t2_samples=48, energy_samples=128, eval_samples=16, seed=1)

    trunk_ref = copy.deepcopy(trunk).eval()
    t2_ref = copy.deepcopy(t2).eval()

    rep_a = WS.surgery_a_affine_bn_fold(net1, trunk, t2, data, nbt=200, var_floor=1e-4, batch_size=32)
    ver_a = WS.verify_outputs(trunk_ref, t2_ref, trunk, t2, data, tol=1e-4)
    assert ver_a["worst"] < 1e-5, f"Expected <1e-5 exact affine fold diff, got {ver_a}"

    # Verify every BN got nbt=200, dead channel clamped to var_floor=1e-4, and live varRatio == 1.0
    assert abs(float(net1.blocks[1].b2.running_var[0].item()) - 1e-4) < 1e-7
    for row in rep_a["after"]:
        assert row["nbt"] == 200, row
        if row["dead_ch"] == 0:
            assert abs(row["var_ratio_med"] - 1.0) < 1e-4, row
    print(f"[PASS] test_surgery_a_exact_bn_folding_unit (worst_diff={ver_a['worst']:.2e})")


def test_surgery_b_exact_net2wider_twins_unit():
    SL.GPOOL = True
    SL.GPOOL_SE = True
    SL.NORM = "bn"
    torch.manual_seed(11)
    net1 = L.build_t1("pos:16x1")
    trunk = L.Trunk(net1, update_unused_head_bn=False).eval()
    t2_small = L.T2Net(16, 16, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True).eval()
    with torch.no_grad():
        # Give non-zero kid/move_gather/vconv weights so gradients flow richly
        nn.init.normal_(t2_small.kid.weight, std=0.1)
        nn.init.normal_(t2_small.move_gather.q.weight, std=0.1)
        nn.init.normal_(t2_small.move_gather.k.weight, std=0.1)

    t2_wide, expected_res_pairs, _ = _widen_t2_exact_net2wider(t2_small, c_new=24, blocks_new=3, seed=99)

    with tempfile.TemporaryDirectory() as td:
        _make_synth_dataset(td, n_t1=64, n_t2=80, n_e_groups=10, seed=2)
        data = WS.sample_real_data([td], t1_samples=48, t2_samples=64, energy_samples=128, eval_samples=16, seed=2)

    # Confirm exact Net2WiderNet equivalence before surgery
    with torch.no_grad():
        idx = torch.arange(data["t2_eval_ds"].n)
        h = trunk.forward_trunk(data["t2_eval_ds"].rx(idx))
        nx = data["t2_eval_ds"].nx(idx)
        o_small = t2_small(h, nx)
        o_wide = t2_wide(h, nx)
        w_diff = max(float((a - b).abs().max()) for a, b in zip(o_small, o_wide))
        assert w_diff < 1e-5, f"Net2WiderNet fixture mismatch: {w_diff}"

    trunk_ref = copy.deepcopy(trunk).eval()
    t2_ref = copy.deepcopy(t2_wide).eval()

    # Baseline 10-step micro-train on un-surgeried exact twins (should stay ~1.0000 stuck!)
    det0 = WS.detect_t2_twin_pairs(t2_wide, inp_cos_thresh=0.99, mid_cos_thresh=0.90)
    got_pairs = sorted((i, j) for i, j, _ in det0["res_pairs"])
    assert got_pairs == expected_res_pairs, (got_pairs, expected_res_pairs)
    assert sorted(det0["mid_pairs"].keys()) == [0, 1], det0["mid_pairs"].keys()

    mt_base = WS.verify_micro_train(
        trunk_ref, t2_ref, data, det0["res_pairs"], det0["mid_pairs"], steps=10, lr=1e-3, batch_size=32, freeze_bn=True, seed=0
    )

    # Now apply Surgery A + Surgery B
    WS.surgery_a_affine_bn_fold(net1, trunk, t2_wide, data, nbt=200, var_floor=1e-4, batch_size=32)
    rep_b = WS.surgery_b_break_twin_symmetry(
        t2_wide, trunk, data, inp_cos_thresh=0.99, mid_cos_thresh=0.90, antithetic_eps=0.25, gauge_scale_i=1.25, gauge_scale_j=0.12, seed=0
    )
    ver_ab = WS.verify_outputs(trunk_ref, t2_ref, trunk, t2_wide, data, tol=1e-4)

    # Full antithetic eps must have been applied since f_i == f_j identically!
    assert abs(rep_b["antithetic_eps_applied"] - 0.25) < 1e-9, rep_b
    assert ver_ab["worst"] < 1e-4, ver_ab

    mt_surg = WS.verify_micro_train(
        trunk, t2_wide, data, det0["res_pairs"], det0["mid_pairs"], steps=10, lr=1e-3, batch_size=32, bn_momentum=0.02, freeze_bn=False, seed=0
    )
    # Surgeried twin cosine must drop decisively across inp.0 and blocks.0..1 vs stuck baseline (~0.0)!
    assert mt_surg["cos_delta"]["inp.0"] < -2e-4, (mt_base["cos_delta"], mt_surg["cos_delta"])
    assert mt_surg["cos_delta"]["inp.0"] < mt_base["cos_delta"]["inp.0"] - 2e-4
    assert mt_surg["cos_delta"]["blocks.0.c1"] < -1e-3, (mt_base["cos_delta"], mt_surg["cos_delta"])
    assert mt_surg["cos_delta"]["blocks.1.c2"] < -2e-3, (mt_base["cos_delta"], mt_surg["cos_delta"])
    print(
        f"[PASS] test_surgery_b_exact_net2wider_twins_unit "
        f"(step0_diff={ver_ab['worst']:.2e}, base_dcos={mt_base['cos_delta']['inp.0']:+.6f}, surg_dcos={mt_surg['cos_delta']['inp.0']:+.6f})"
    )


def test_surgery_cli_end_to_end_and_ort():
    SL.GPOOL = True
    SL.GPOOL_SE = True
    SL.NORM = "bn"
    torch.manual_seed(21)
    net1 = L.build_t1("pos:16x1")
    trunk = L.Trunk(net1, update_unused_head_bn=False).eval()
    t2_small = L.T2Net(16, 16, 2, lview=True, energy_arch="conv3x3_pool", kid_move_gather=True).eval()
    with torch.no_grad():
        nn.init.normal_(t2_small.kid.weight, std=0.1)
    t2_wide, _, _ = _widen_t2_exact_net2wider(t2_small, c_new=24, blocks_new=3, seed=7)
    with torch.no_grad():
        for m in net1.modules():
            if isinstance(m, WS.BN_TYPES):
                m.running_var.fill_(16.0)
                m.num_batches_tracked.fill_(600)

    with tempfile.TemporaryDirectory() as td:
        in_dir = os.path.join(td, "in_ckpt")
        out_dir = os.path.join(td, "out_ckpt")
        data_dir = os.path.join(td, "data_gen0")
        os.makedirs(in_dir, exist_ok=True)
        _make_synth_dataset(data_dir, n_t1=64, n_t2=80, n_e_groups=10, seed=3)

        torch.save(net1.state_dict(), os.path.join(in_dir, "net.pt"))
        torch.save(t2_wide.state_dict(), os.path.join(in_dir, "t2.pt"))
        in_meta = {
            "t1_arch": "pos:16x1",
            "arch": "24x3",
            "lview": True,
            "lview_v2": True,
            "t1_node": True,
            "t1_from_t2": False,
            "norm": "bn",
            "gpool": True,
            "gpool_se": True,
            "kid_move_gather": True,
            "energy_arch": "conv3x3_pool",
        }
        with open(os.path.join(in_dir, "meta.json"), "w") as f:
            json.dump(in_meta, f, indent=1)
        L.export_onnx(trunk, t2_wide, in_dir, "cpu", t1_node=True, lview_v2=True)

        cmd = [
            sys.executable, SURGERY_PATH,
            "--in-dir", in_dir,
            "--out-dir", out_dir,
            "--data-dirs", data_dir,
            "--t1-samples", "48",
            "--t2-samples", "64",
            "--energy-samples", "64",
            "--eval-samples", "16",
            "--micro-train-steps", "10",
            "--micro-train-lr", "1e-3",
        ]
        res = subprocess.run(cmd, env=_cpu_env(), capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"weight_surgery_phase4.py failed:\n{res.stdout}\n{res.stderr}")

        for fn in ("net.pt", "t2.pt", "meta.json", "lattice.json", "tier1.onnx", "tier2.onnx", "surgery_report.json"):
            assert os.path.exists(os.path.join(out_dir, fn)), f"Missing {fn}"

        out_meta = json.load(open(os.path.join(out_dir, "meta.json")))
        for k, v in in_meta.items():
            assert out_meta[k] == v, f"meta key {k} changed: {out_meta[k]} vs {v}"
        assert out_meta["phase4_surgery"]["verify_after_a_worst"] < 1e-4
        assert out_meta["phase4_surgery"]["verify_after_ab_worst"] < 1e-4
        assert out_meta["phase4_surgery"]["verify_onnx_ort_worst"] < 5e-4
        out_lat = json.load(open(os.path.join(out_dir, "lattice.json")))
        assert out_lat["c_trunk"] == 16 and out_lat["lview"] is True and out_lat["lview_v2"] is True

        rep = json.load(open(os.path.join(out_dir, "surgery_report.json")))
        assert rep["verify_onnx_ort"]["ref_source"] == "in_dir_onnx"
        assert rep["micro_train"]["cos_delta"]["inp.0"] < -1e-5, rep["micro_train"]
        assert rep["micro_train"]["cos_delta"]["blocks.0.c1"] < -5e-4, rep["micro_train"]

    print(
        f"[PASS] test_surgery_cli_end_to_end_and_ort "
        f"(ort_worst={rep['verify_onnx_ort']['worst_scalar']:.2e}, dcos={rep['micro_train']['cos_delta']['inp.0']:+.5f})"
    )


def test_learner_bn_momentum_and_fixed_holdout_cli():
    with tempfile.TemporaryDirectory() as td:
        train_dir = os.path.join(td, "gen0")
        fixed_dir = os.path.join(td, "fixed_ho")
        _make_synth_dataset(train_dir, n_t1=48, n_t2=48, n_e_groups=8, seed=10)
        _make_synth_dataset(fixed_dir, n_t1=32, n_t2=32, n_e_groups=6, seed=20)
        env = _cpu_env()

        base_cmd = [
            sys.executable, LEARNER_PATH,
            "--data", train_dir,
            "--t1-arch", "pos:16x1", "--arch", "16x1",
            "--lview", "--t1-node", "--energy-arch", "conv3x3_pool",
            "--energy-target", "pairwise_ver", "--energy-detach",
            "--batch", "16", "--t1-batch", "16", "--energy-batch", "4",
            "--epochs", "0.5", "--bn-recal", "0", "--energy-bn-recal", "0",
            "--no-steps-export-onnx", "--skip-holdout-before", "--seed", "7",
        ]

        # 1. Validation checks
        for bad_args in (
            ["--bn-momentum", "0.0"],
            ["--bn-momentum", "1.5"],
            ["--fixed-holdout-dir", os.path.join(td, "does_not_exist")],
        ):
            r_bad = subprocess.run(base_cmd + ["--out", os.path.join(td, "bad")] + bad_args, env=env, capture_output=True, text=True)
            assert r_bad.returncode != 0, f"Expected validation error for {bad_args}"

        # 2. Legacy baseline (no new flags)
        out_leg = os.path.join(td, "out_leg")
        r_leg = subprocess.run(base_cmd + ["--out", out_leg], env=env, capture_output=True, text=True)
        if r_leg.returncode != 0:
            raise RuntimeError(f"legacy run failed:\n{r_leg.stdout}\n{r_leg.stderr}")
        meta_leg = json.load(open(os.path.join(out_leg, "meta.json")))
        for k in ("bn_momentum", "fixed_holdout_dir", "fixed_holdout"):
            assert k not in meta_leg, f"Unexpected key {k} in legacy meta.json"
        assert "fixed_holdout after:" not in r_leg.stdout

        # 3. --fixed-holdout-dir ONLY (must leave trained net.pt/t2.pt bit-exact identical to legacy!)
        out_fh = os.path.join(td, "out_fh")
        r_fh = subprocess.run(base_cmd + ["--out", out_fh, "--fixed-holdout-dir", fixed_dir], env=env, capture_output=True, text=True)
        if r_fh.returncode != 0:
            raise RuntimeError(f"fixed_holdout run failed:\n{r_fh.stdout}\n{r_fh.stderr}")
        m_line = re.search(r"^fixed_holdout after:\s*(\{.*\})$", r_fh.stdout, flags=re.MULTILINE)
        assert m_line is not None, f"Missing 'fixed_holdout after:' line in stdout:\n{r_fh.stdout}"
        fh_json = json.loads(m_line.group(1))
        for k in ("prior", "prior_excess", "value", "node", "t1_bce_excess", "t1_mse", "node_mse", "value_mse", "energy_excess"):
            assert k in fh_json and math.isfinite(fh_json[k]), (k, fh_json)
        meta_fh = json.load(open(os.path.join(out_fh, "meta.json")))
        assert meta_fh["fixed_holdout_dir"] == fixed_dir
        assert meta_fh["fixed_holdout"] == fh_json
        # Bit-exact training invariance check (zero leakage / RNG disturbance)
        sd1_leg = torch.load(os.path.join(out_leg, "net.pt"), map_location="cpu", weights_only=False)
        sd1_fh = torch.load(os.path.join(out_fh, "net.pt"), map_location="cpu", weights_only=False)
        sd2_leg = torch.load(os.path.join(out_leg, "t2.pt"), map_location="cpu", weights_only=False)
        sd2_fh = torch.load(os.path.join(out_fh, "t2.pt"), map_location="cpu", weights_only=False)
        for k in sd1_leg:
            assert torch.equal(sd1_leg[k], sd1_fh[k]), f"net.pt tensor {k} differed with --fixed-holdout-dir!"
        for k in sd2_leg:
            assert torch.equal(sd2_leg[k], sd2_fh[k]), f"t2.pt tensor {k} differed with --fixed-holdout-dir!"

        # 4. --bn-momentum 0.02 (unfrozen BN) vs default 0.1 must move running_mean smoothly & slower!
        out_mom = os.path.join(td, "out_mom")
        r_mom = subprocess.run(
            base_cmd + [
                "--out", out_mom,
                "--t1", os.path.join(out_leg, "net.pt"),
                "--init", os.path.join(out_leg, "t2.pt"),
                "--bn-momentum", "0.02",
                "--fixed-holdout-dir", fixed_dir,
            ],
            env=env, capture_output=True, text=True,
        )
        if r_mom.returncode != 0:
            raise RuntimeError(f"bn_momentum run failed:\n{r_mom.stdout}\n{r_mom.stderr}")
        assert "bn_momentum: 0.02 applied to" in r_mom.stdout, r_mom.stdout
        meta_mom = json.load(open(os.path.join(out_mom, "meta.json")))
        assert meta_mom["bn_momentum"] == 0.02

        out_def = os.path.join(td, "out_def")
        r_def = subprocess.run(
            base_cmd + [
                "--out", out_def,
                "--t1", os.path.join(out_leg, "net.pt"),
                "--init", os.path.join(out_leg, "t2.pt"),
            ],
            env=env, capture_output=True, text=True,
        )
        assert r_def.returncode == 0
        sd1_mom = torch.load(os.path.join(out_mom, "net.pt"), map_location="cpu", weights_only=False)
        sd1_def = torch.load(os.path.join(out_def, "net.pt"), map_location="cpu", weights_only=False)
        d_mom = float((sd1_mom["stem.1.running_mean"] - sd1_leg["stem.1.running_mean"]).abs().mean())
        d_def = float((sd1_def["stem.1.running_mean"] - sd1_leg["stem.1.running_mean"]).abs().mean())
        assert d_mom > 0.0 and d_mom < d_def, f"Expected 0 < d_mom < d_def, got {d_mom} vs {d_def}"

        # 5. --bn-momentum 0.02 + --freeze-bn must keep BN stats bit-exact frozen!
        out_frz = os.path.join(td, "out_frz")
        r_frz = subprocess.run(
            base_cmd + [
                "--out", out_frz,
                "--t1", os.path.join(out_leg, "net.pt"),
                "--init", os.path.join(out_leg, "t2.pt"),
                "--freeze-bn", "--bn-momentum", "0.02",
            ],
            env=env, capture_output=True, text=True,
        )
        assert r_frz.returncode == 0
        sd1_frz = torch.load(os.path.join(out_frz, "net.pt"), map_location="cpu", weights_only=False)
        assert torch.equal(sd1_frz["stem.1.running_mean"], sd1_leg["stem.1.running_mean"])
        assert torch.equal(sd1_frz["stem.1.running_var"], sd1_leg["stem.1.running_var"])

    print(f"[PASS] test_learner_bn_momentum_and_fixed_holdout_cli (d_mom={d_mom:.5f} < d_def={d_def:.5f})")


if __name__ == "__main__":
    assert not torch.cuda.is_available(), "STRICT RULE VIOLATION: CUDA must be disabled!"
    test_surgery_a_exact_bn_folding_unit()
    test_surgery_b_exact_net2wider_twins_unit()
    test_surgery_cli_end_to_end_and_ort()
    test_learner_bn_momentum_and_fixed_holdout_cli()
    print("\nALL PHASE 4 WEIGHT SURGERY & LEARNER CPU TESTS PASSED!")
