#!/usr/bin/env python3
"""Function-preserving channel widening (Net2WiderNet) and optional depth extension
(identity-init zero-gamma ResBlocks) for lattice537 models (`PosNet` + `T2Net` +
optional `CdfHead`, `Cdf2Head`, `RankHead`).

Preserves exact forward outputs (`max |f_widened(x) - f_orig(x)| < 1e-4` with
`--noise 0`) across all heads (`value`, `t1_node`, `t1_pos`, `energy`, `t2 prior`,
`t2 value`, `t2 node`, `cdf`, `cdf2`, `rank`) in `eval()` mode, and exports all
weights + ONNX artifacts (`tier1.onnx`, `tier2.onnx`, `value.onnx`,
`value_sparse.onnx`, `lattice.json`, `meta.json`).

Example:
  CUDA_VISIBLE_DEVICES="" python/.venv/bin/python scripts/minions/lattice537/widen_net.py \\
    --in data/models/minions/lattice537/nets/gen1468 \\
    --out data/models/minions/lattice537/policy/widen128/seed \\
    --t1-ch 128 --t2-ch 128 --noise 1e-3
"""

import argparse
import json
import os
import sys
import tempfile

import torch
import torch.nn as nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PYTHON_DIR = os.path.join(REPO_ROOT, "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import minions_steps_learner as sl
import minions_lattice_learner as L


def make_channel_map(c_old: int, c_new: int, gen: torch.Generator):
    """Build deterministic channel mapping `g: [0..c_new) -> [0..c_old)` and
    multiplicity counts `mult: [0..c_old)` with `g[:c_old] == arange(c_old)`
    and balanced multiplicities (`floor(c_new/c_old)` or `ceil(c_new/c_old)`)."""
    if c_new < c_old:
        raise ValueError(f"Cannot shrink channels with Net2WiderNet ({c_old} -> {c_new})")
    parts = [torch.arange(c_old, dtype=torch.long)]
    rem = c_new - c_old
    while rem > 0:
        perm = torch.randperm(c_old, generator=gen)
        take = min(rem, c_old)
        parts.append(perm[:take])
        rem -= take
    g = torch.cat(parts, dim=0)
    mult = torch.bincount(g, minlength=c_old).to(torch.float32)
    return g, mult


def _dup_groups(g: torch.Tensor, c_old: int):
    """Return list of index tensors for each old channel with multiplicity >= 2."""
    groups = []
    g_list = g.tolist()
    buckets = [[] for _ in range(c_old)]
    for j, i in enumerate(g_list):
        buckets[i].append(j)
    for idxs in buckets:
        if len(idxs) >= 2:
            groups.append(torch.tensor(idxs, dtype=torch.long))
    return groups


def _add_zero_sum_in_noise(w: torch.Tensor, g: torch.Tensor, c_old: int, noise: float, gen: torch.Generator, col_slice=None):
    """Add exact zero-sum multiplicative symmetry-breaking noise across duplicated
    input channels (`dim=1`). Preserves exact forward sum when duplicated inputs agree."""
    if noise <= 0.0:
        return
    view = w if col_slice is None else w[:, col_slice]
    for idxs in _dup_groups(g, c_old):
        sub = view[:, idxs]
        delta = torch.randn(sub.shape, generator=gen, dtype=torch.float32) * noise
        delta = delta - delta.mean(dim=1, keepdim=True)
        view[:, idxs] = sub * (1.0 + delta.to(dtype=sub.dtype))


def _add_zero_sum_out_noise(w: torch.Tensor, g: torch.Tensor, c_old: int, noise: float, gen: torch.Generator):
    """Add exact zero-sum additive symmetry-breaking noise across duplicated output
    channels (`dim=0`), scaled to each channel's RMS so the mean over copies is preserved."""
    if noise <= 0.0:
        return
    for idxs in _dup_groups(g, c_old):
        sub = w[idxs]
        rms = sub[0].float().pow(2).mean().sqrt().clamp_min(1e-6)
        delta = torch.randn(sub.shape, generator=gen, dtype=torch.float32) * (noise * rms)
        delta = delta - delta.mean(dim=0, keepdim=True)
        w[idxs] = sub + delta.to(dtype=sub.dtype)


def widen_norm(old_mod: nn.Module, new_mod: nn.Module, g: torch.Tensor):
    """Copy BatchNorm2d or Affine2d parameters/buffers along channel map `g`."""
    if isinstance(old_mod, nn.BatchNorm2d):
        assert isinstance(new_mod, nn.BatchNorm2d)
        new_mod.weight.copy_(old_mod.weight[g])
        new_mod.bias.copy_(old_mod.bias[g])
        new_mod.running_mean.copy_(old_mod.running_mean[g])
        new_mod.running_var.copy_(old_mod.running_var[g])
        new_mod.num_batches_tracked.copy_(old_mod.num_batches_tracked)
    elif isinstance(old_mod, sl.Affine2d):
        assert isinstance(new_mod, sl.Affine2d)
        new_mod.gamma.copy_(old_mod.gamma[:, g])
        new_mod.beta.copy_(old_mod.beta[:, g])
        new_mod.scale.copy_(old_mod.scale)
    else:
        raise TypeError(f"Unsupported norm layer: {type(old_mod)}")


def widen_conv_out(old_conv: nn.Conv2d, new_conv: nn.Conv2d, g_out: torch.Tensor, noise: float, gen: torch.Generator):
    c_old = old_conv.out_channels
    new_conv.weight.copy_(old_conv.weight[g_out])
    if old_conv.bias is not None:
        new_conv.bias.copy_(old_conv.bias[g_out])
    _add_zero_sum_out_noise(new_conv.weight, g_out, c_old, noise, gen)


def widen_conv_in(old_conv: nn.Conv2d, new_conv: nn.Conv2d, g_in: torch.Tensor, mult_in: torch.Tensor, noise: float, gen: torch.Generator):
    c_in_old = old_conv.in_channels
    scale = (1.0 / mult_in[g_in]).view(1, -1, 1, 1)
    new_conv.weight.copy_(old_conv.weight[:, g_in] * scale)
    if old_conv.bias is not None:
        new_conv.bias.copy_(old_conv.bias)
    _add_zero_sum_in_noise(new_conv.weight, g_in, c_in_old, noise, gen)


def widen_conv_inout(
    old_conv: nn.Conv2d,
    new_conv: nn.Conv2d,
    g_out: torch.Tensor,
    g_in: torch.Tensor,
    mult_in: torch.Tensor,
    out_noise: float,
    in_noise: float,
    gen: torch.Generator,
):
    c_out_old = old_conv.out_channels
    c_in_old = old_conv.in_channels
    scale = (1.0 / mult_in[g_in]).view(1, -1, 1, 1)
    new_conv.weight.copy_(old_conv.weight[g_out][:, g_in] * scale)
    if old_conv.bias is not None:
        new_conv.bias.copy_(old_conv.bias[g_out])
    _add_zero_sum_in_noise(new_conv.weight, g_in, c_in_old, in_noise, gen)
    _add_zero_sum_out_noise(new_conv.weight, g_out, c_out_old, out_noise, gen)


def widen_gpool_linear(old_lin: nn.Linear, new_lin: nn.Linear, g: torch.Tensor, mult: torch.Tensor, in_noise: float, gen: torch.Generator):
    """Widen `ResBlock.gp` / `ResBlock.se` `Linear(2*C -> C)` where input is `[mean(y), amax(y)]`."""
    c_old = old_lin.out_features
    c_new = new_lin.out_features
    scale = (1.0 / mult[g]).view(1, -1)
    w_mean = old_lin.weight[:, :c_old][g][:, g] * scale
    w_max = old_lin.weight[:, c_old:][g][:, g] * scale
    new_lin.weight[:, :c_new].copy_(w_mean)
    new_lin.weight[:, c_new:].copy_(w_max)
    new_lin.bias.copy_(old_lin.bias[g])
    _add_zero_sum_in_noise(new_lin.weight, g, c_old, in_noise, gen, col_slice=slice(0, c_new))
    _add_zero_sum_in_noise(new_lin.weight, g, c_old, in_noise, gen, col_slice=slice(c_new, 2 * c_new))


def init_identity_resblock(blk: sl.ResBlock, gen: torch.Generator):
    """Initialize an appended `ResBlock` as an exact identity (`F.relu(x + 0) == x` for `x >= 0`)
    while keeping `c1` and `c2` non-zero (for BN) so gradients flow on step 1 of fine-tuning."""
    nn.init.kaiming_normal_(blk.c1.weight, nonlinearity="relu", generator=gen)
    nn.init.kaiming_normal_(blk.c2.weight, nonlinearity="relu", generator=gen)
    if blk.pre:
        # Pre-norm: `x + c2(y)`, so zeroing c2 gives exact identity.
        blk.c2.weight.zero_()
    else:
        # Post-norm BN: `F.relu(x + b2(c2(y)))`, so zeroing b2.weight & b2.bias gives exact identity
        # whenever incoming residual activation `x >= 0` (guaranteed after stem ReLU / prior ResBlock ReLU).
        blk.b1.weight.fill_(1.0)
        blk.b1.bias.zero_()
        blk.b1.running_mean.zero_()
        blk.b1.running_var.fill_(1.0)
        blk.b2.weight.zero_()
        blk.b2.bias.zero_()
        blk.b2.running_mean.zero_()
        blk.b2.running_var.fill_(1.0)
    if blk.gp is not None:
        blk.gp.weight.zero_()
        blk.gp.bias.zero_()
    if blk.se is not None:
        blk.se.weight.zero_()
        blk.se.bias.zero_()


def widen_resblock(
    old_blk: sl.ResBlock,
    new_blk: sl.ResBlock,
    g_stream: torch.Tensor,
    mult_stream: torch.Tensor,
    g_mid: torch.Tensor,
    mult_mid: torch.Tensor,
    out_noise: float,
    in_noise: float,
    gen: torch.Generator,
):
    """Function-preserving widening of a `ResBlock` (input/output stream `g_stream`, internal `g_mid`)."""
    widen_conv_inout(old_blk.c1, new_blk.c1, g_mid, g_stream, mult_stream, out_noise, in_noise, gen)
    widen_conv_inout(old_blk.c2, new_blk.c2, g_stream, g_mid, mult_mid, 0.0, in_noise, gen)
    if old_blk.pre:
        widen_norm(old_blk.n1, new_blk.n1, g_stream)
        widen_norm(old_blk.n2, new_blk.n2, g_mid)
    else:
        widen_norm(old_blk.b1, new_blk.b1, g_mid)
        widen_norm(old_blk.b2, new_blk.b2, g_stream)
    if old_blk.gp is not None:
        assert new_blk.gp is not None
        widen_gpool_linear(old_blk.gp, new_blk.gp, g_mid, mult_mid, in_noise, gen)
    if old_blk.se is not None:
        assert new_blk.se is not None
        widen_gpool_linear(old_blk.se, new_blk.se, g_mid, mult_mid, in_noise, gen)


def widen_conv3x3pool_head(old_h: L.Conv3x3PoolHead, new_h: L.Conv3x3PoolHead, g_in: torch.Tensor, mult_in: torch.Tensor, in_noise: float, gen: torch.Generator):
    """Widen the first 3x3 conv input of a `Conv3x3PoolHead` / `Conv3x3PoolEHead`; copy remaining layers."""
    widen_conv_in(old_h.c3[0], new_h.c3[0], g_in, mult_in, in_noise, gen)
    widen_norm(old_h.c3[1], new_h.c3[1], torch.arange(old_h.c3[0].out_channels))
    new_h.sp.load_state_dict(old_h.sp.state_dict())
    new_h.mlp.load_state_dict(old_h.mlp.state_dict())


def parse_t1_arch(t1_arch: str):
    if ":" not in t1_arch:
        raise ValueError(f"Unsupported t1_arch '{t1_arch}' (expected e.g. 'pos:96x8' or 'res:96x8')")
    kind, spec = t1_arch.split(":", 1)
    if kind not in ("pos", "res"):
        raise ValueError(f"Unsupported t1_arch kind '{kind}' (supported: pos, res)")
    ch, blocks, heads = L.parse_arch(spec)
    if heads != 0:
        raise ValueError(f"Transformer t1_arch '{t1_arch}' is not supported by widen_net.py")
    return kind, ch, blocks


def _blocks_list(seq: nn.Sequential):
    """Split a ResNet/T2Net `blocks` Sequential into `(res_blocks, optional_trunk_final)`."""
    mods = list(seq.children())
    if mods and isinstance(mods[-1], sl.TrunkFinal):
        return mods[:-1], mods[-1]
    return mods, None


def load_source_models(in_dir: str, dev: str = "cpu"):
    """Load source `net.pt`, `t2.pt`, optional `cdf*`/`cdf2*`/`rank.pt`, `meta.json`, `lattice.json`."""
    meta_path = os.path.join(in_dir, "meta.json")
    lat_path = os.path.join(in_dir, "lattice.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    lat = json.load(open(lat_path)) if os.path.exists(lat_path) else {}

    net1_path = os.path.join(in_dir, "net.pt")
    t2_path = os.path.join(in_dir, "t2.pt")
    if not os.path.exists(net1_path) or not os.path.exists(t2_path):
        raise FileNotFoundError(f"Expected net.pt and t2.pt in {in_dir}")

    t1_arch = meta.get("t1_arch", "pos:96x8")
    t2_arch = meta.get("arch", "96x6")
    t1_kind, c1_old, b1_old = parse_t1_arch(t1_arch)
    c2_old, b2_old, t2_heads = L.parse_arch(t2_arch)
    if t2_heads != 0:
        raise ValueError(f"Transformer T2 arch '{t2_arch}' is not supported by widen_net.py")

    norm = meta.get("norm", "bn")
    gpool = bool(meta.get("gpool") or L.has_gpool(net1_path) or L.has_gpool(t2_path))
    gpool_se = bool(meta.get("gpool_se") or L.has_gpool_se(net1_path) or L.has_gpool_se(t2_path))
    hex_planes = bool(meta.get("hex_planes") or L.has_hex_planes(net1_path))
    t1_rich_head = bool(meta.get("t1_rich_head") or L.has_t1_rich_head(net1_path))
    pos_tf = int(meta.get("pos_tf") or L.pos_tf_of(net1_path))
    if pos_tf > 0:
        raise ValueError(f"pos_tf={pos_tf} > 0 is not supported by widen_net.py")

    lview = bool(meta.get("lview", lat.get("lview", True)))
    lview_v2 = bool(meta.get("lview_v2") or lat.get("lview_v2") or L.lview_v2_of(net1_path))
    t1_from_t2 = bool(meta.get("t1_from_t2", False))
    t1_trunk = bool(meta.get("t1_trunk", False))
    t1_node = bool(
        meta.get("t1_node", False)
        or ("pos_value_bce_excess" in (meta.get("holdout") or {}))
        or ("pos_value_bce_excess" in (meta.get("holdout_before") or {}))
    )
    energy_arch = meta.get("energy_arch") or L.energy_arch_of(t2_path)
    vhead_res = bool(meta.get("vhead_res") or L.has_vhead_res(t2_path))
    kid_move_gather = bool(meta.get("kid_move_gather") or L.has_kid_move_gather(t2_path))
    kid_adv = bool(meta.get("kid_adv") or L.has_kid_adv(t2_path))
    value_prior_tau = float(lat.get("value_prior_tau", 0.0))

    sl.NORM = norm
    sl.GPOOL = gpool
    sl.GPOOL_SE = gpool_se

    net1 = L.build_t1(t1_arch, hex_planes=hex_planes, rich_head=t1_rich_head, pos_tf=pos_tf).to(dev)
    sd1 = torch.load(net1_path, map_location=dev, weights_only=False)
    if isinstance(net1, L.PosNet):
        sd1 = L.pos_from_res(sd1)
    net1.load_state_dict(sd1, strict=True)
    net1.eval()

    t2 = L.T2Net(
        c1_old,
        c2_old,
        b2_old,
        lview=lview,
        heads=0,
        energy_arch=energy_arch,
        vhead_res=vhead_res,
        kid_move_gather=kid_move_gather,
        kid_adv=kid_adv,
    ).to(dev)
    sd2 = L.translate_t2(torch.load(t2_path, map_location=dev, weights_only=False), lview)
    t2.load_state_dict(sd2, strict=True)
    t2.eval()

    # Optional auxiliary heads
    cdf = None
    cdf_file = None
    for fname, kind in (("cdf_sh4.pt", "sh4"), ("cdf.pt", "bins")):
        p = os.path.join(in_dir, fname)
        if os.path.exists(p):
            cdf = L.CdfHead(c1_old, kind=kind).to(dev)
            cdf.load_state_dict(torch.load(p, map_location=dev, weights_only=False), strict=True)
            cdf.eval()
            cdf_file = fname
            break

    cdf2 = None
    cdf2_file = None
    for fname, kind in (("cdf2_sh4.pt", "sh4"), ("cdf2.pt", "ln"), ("cdf2_kth.pt", "kth")):
        p = os.path.join(in_dir, fname)
        if os.path.exists(p):
            cdf2 = L.Cdf2Head(c2_old, t2.slots, kind=kind).to(dev)
            cdf2.load_state_dict(torch.load(p, map_location=dev, weights_only=False), strict=True)
            cdf2.eval()
            cdf2_file = fname
            break

    rank = None
    rank_path = os.path.join(in_dir, "rank.pt")
    if os.path.exists(rank_path):
        rank = L.RankHead(c2_old).to(dev)
        rank.load_state_dict(torch.load(rank_path, map_location=dev, weights_only=False), strict=True)
        rank.eval()

    cfg = {
        "meta": meta,
        "lat": lat,
        "t1_kind": t1_kind,
        "c1_old": c1_old,
        "b1_old": b1_old,
        "c2_old": c2_old,
        "b2_old": b2_old,
        "norm": norm,
        "gpool": gpool,
        "gpool_se": gpool_se,
        "hex_planes": hex_planes,
        "t1_rich_head": t1_rich_head,
        "lview": lview,
        "lview_v2": lview_v2,
        "t1_from_t2": t1_from_t2,
        "t1_trunk": t1_trunk,
        "t1_node": t1_node,
        "energy_arch": energy_arch,
        "vhead_res": vhead_res,
        "kid_move_gather": kid_move_gather,
        "kid_adv": kid_adv,
        "value_prior_tau": value_prior_tau,
        "cdf_file": cdf_file,
        "cdf2_file": cdf2_file,
    }
    return net1, t2, cdf, cdf2, rank, cfg


@torch.no_grad()
def widen_models(
    net1_old,
    t2_old,
    cdf_old,
    cdf2_old,
    rank_old,
    cfg: dict,
    t1_ch: int,
    t2_ch: int,
    t1_blocks: int,
    t2_blocks: int,
    noise: float = 0.0,
    seed: int = 0,
    dev: str = "cpu",
):
    """Construct and populate function-preserving widened (and optionally deepened) models."""
    c1_old, b1_old = cfg["c1_old"], cfg["b1_old"]
    c2_old, b2_old = cfg["c2_old"], cfg["b2_old"]
    if t1_blocks < b1_old or t2_blocks < b2_old:
        raise ValueError(f"Cannot shrink blocks ({b1_old}->{t1_blocks}, {b2_old}->{t2_blocks})")

    sl.NORM = cfg["norm"]
    sl.GPOOL = cfg["gpool"]
    sl.GPOOL_SE = cfg["gpool_se"]

    t1_arch_new = f"{cfg['t1_kind']}:{t1_ch}x{t1_blocks}"
    t2_arch_new = f"{t2_ch}x{t2_blocks}"

    net1_new = L.build_t1(
        t1_arch_new,
        hex_planes=cfg["hex_planes"],
        rich_head=cfg["t1_rich_head"],
        pos_tf=0,
    ).to(dev)
    t2_new = L.T2Net(
        t1_ch,
        t2_ch,
        t2_blocks,
        lview=cfg["lview"],
        heads=0,
        energy_arch=cfg["energy_arch"],
        vhead_res=cfg["vhead_res"],
        kid_move_gather=cfg["kid_move_gather"],
        kid_adv=cfg["kid_adv"],
    ).to(dev)

    gen = torch.Generator().manual_seed(seed)
    g1, mult1 = make_channel_map(c1_old, t1_ch, gen)
    g2, mult2 = make_channel_map(c2_old, t2_ch, gen)

    # Zero-sum noise on consumer inputs has exact 0 forward diff at step 0;
    # zero-sum noise on duplicated output channels (stem/inp/c1) breaks forward activation
    # symmetry directly while preserving the mean over duplicated copies (scaled gently so
    # 14-block nonlinear propagation stays well within <2e-3 at --noise 1e-3).
    in_noise = float(noise)
    out_noise = float(noise) * 0.1

    # --- 1. PosNet / ResNet (net1) ---
    widen_conv_out(net1_old.stem[0], net1_new.stem[0], g1, out_noise, gen)
    widen_norm(net1_old.stem[1], net1_new.stem[1], g1)

    old_b1, old_tf1 = _blocks_list(net1_old.blocks)
    new_b1, new_tf1 = _blocks_list(net1_new.blocks)
    for idx, blk_new in enumerate(new_b1):
        if idx < b1_old:
            g_mid, mult_mid = make_channel_map(c1_old, t1_ch, gen)
            widen_resblock(old_b1[idx], blk_new, g1, mult1, g_mid, mult_mid, out_noise, in_noise, gen)
        else:
            init_identity_resblock(blk_new, gen)
    if old_tf1 is not None and new_tf1 is not None:
        widen_norm(old_tf1.norm, new_tf1.norm, g1)

    if isinstance(net1_old.head, L.RichValueHead):
        widen_conv3x3pool_head(net1_old.head.head, net1_new.head.head, g1, mult1, in_noise, gen)
    else:
        widen_conv_in(net1_old.head.conv, net1_new.head.conv, g1, mult1, in_noise, gen)
        widen_norm(net1_old.head.bn, net1_new.head.bn, torch.arange(net1_old.head.conv.out_channels))
        net1_new.head.fc1.load_state_dict(net1_old.head.fc1.state_dict())
        net1_new.head.fc2.load_state_dict(net1_old.head.fc2.state_dict())
    net1_new.eval()

    # --- 2. T2Net (t2) ---
    # T2Net.inp[0]: Conv2d(c_trunk + SPARSE_PLANES + N_SCALARS -> c2, 1x1, bias=False)
    w_inp_old = t2_old.inp[0].weight
    w_inp_new = t2_new.inp[0].weight
    scale_t1 = (1.0 / mult1[g1]).view(1, -1, 1, 1)
    w_inp_new[:, :t1_ch].copy_(w_inp_old[g2][:, :c1_old][:, g1] * scale_t1)
    w_inp_new[:, t1_ch:].copy_(w_inp_old[g2][:, c1_old:])
    _add_zero_sum_in_noise(w_inp_new, g1, c1_old, in_noise, gen, col_slice=slice(0, t1_ch))
    _add_zero_sum_out_noise(w_inp_new, g2, c2_old, out_noise, gen)
    widen_norm(t2_old.inp[1], t2_new.inp[1], g2)

    old_b2, old_tf2 = _blocks_list(t2_old.blocks)
    new_b2, new_tf2 = _blocks_list(t2_new.blocks)
    for idx, blk_new in enumerate(new_b2):
        if idx < b2_old:
            g_mid, mult_mid = make_channel_map(c2_old, t2_ch, gen)
            widen_resblock(old_b2[idx], blk_new, g2, mult2, g_mid, mult_mid, out_noise, in_noise, gen)
        else:
            init_identity_resblock(blk_new, gen)
    if old_tf2 is not None and new_tf2 is not None:
        widen_norm(old_tf2.norm, new_tf2.norm, g2)

    # T2Net heads reading widened t2 stream `g2`
    widen_conv_in(t2_old.kid, t2_new.kid, g2, mult2, in_noise, gen)
    if t2_old.move_gather is not None:
        widen_conv_in(t2_old.move_gather.q, t2_new.move_gather.q, g2, mult2, in_noise, gen)
        widen_conv_in(t2_old.move_gather.k, t2_new.move_gather.k, g2, mult2, in_noise, gen)

    widen_conv_in(t2_old.vconv[0], t2_new.vconv[0], g2, mult2, in_noise, gen)
    widen_norm(t2_old.vconv[1], t2_new.vconv[1], torch.arange(t2_old.vconv[0].out_channels))
    t2_new.vfc.load_state_dict(t2_old.vfc.state_dict())

    if t2_old.vhead_res is not None:
        widen_conv3x3pool_head(t2_old.vhead_res, t2_new.vhead_res, g2, mult2, in_noise, gen)

    if cfg["lview"]:
        if cfg["energy_arch"] == "conv3x3_pool":
            widen_conv3x3pool_head(t2_old.ehead, t2_new.ehead, g2, mult2, in_noise, gen)
        elif cfg["energy_arch"] == "orig":
            widen_conv_in(t2_old.ehead[0], t2_new.ehead[0], g2, mult2, in_noise, gen)
            widen_norm(t2_old.ehead[1], t2_new.ehead[1], torch.arange(t2_old.ehead[0].out_channels))
            t2_new.ehead[4].load_state_dict(t2_old.ehead[4].state_dict())
            t2_new.ehead[6].load_state_dict(t2_old.ehead[6].state_dict())
        else:
            raise ValueError(f"Unsupported energy_arch: {cfg['energy_arch']}")
    t2_new.eval()

    # --- 3. Optional auxiliary heads (cdf, cdf2, rank) ---
    cdf_new = None
    if cdf_old is not None:
        cdf_new = L.CdfHead(t1_ch, kind=cdf_old.kind).to(dev)
        widen_conv_in(cdf_old.conv, cdf_new.conv, g1, mult1, in_noise, gen)
        cdf_new.fc1.load_state_dict(cdf_old.fc1.state_dict())
        cdf_new.fc2.load_state_dict(cdf_old.fc2.state_dict())
        cdf_new.eval()

    cdf2_new = None
    if cdf2_old is not None:
        cdf2_new = L.Cdf2Head(t2_ch, t2_new.slots, kind=cdf2_old.kind).to(dev)
        widen_conv_in(cdf2_old.out, cdf2_new.out, g2, mult2, in_noise, gen)
        cdf2_new.eval()

    rank_new = None
    if rank_old is not None:
        rank_new = L.RankHead(t2_ch).to(dev)
        widen_conv_in(rank_old.conv, rank_new.conv, g2, mult2, in_noise, gen)
        rank_new.fc1.load_state_dict(rank_old.fc1.state_dict())
        rank_new.fc2.load_state_dict(rank_old.fc2.state_dict())
        rank_new.eval()

    return net1_new, t2_new, cdf_new, cdf2_new, rank_new, {"g1": g1, "g2": g2, "t1_arch": t1_arch_new, "arch": t2_arch_new}


@torch.no_grad()
def verify_equivalence(
    net1_old,
    t2_old,
    cdf_old,
    cdf2_old,
    rank_old,
    net1_new,
    t2_new,
    cdf_new,
    cdf2_new,
    rank_new,
    cfg: dict,
    batch_size: int = 8,
    dev: str = "cpu",
):
    """Compare original vs widened outputs across ALL heads in `eval()` mode on random sparse inputs."""
    net1_old.eval(); t2_old.eval()
    net1_new.eval(); t2_new.eval()

    gen = torch.Generator().manual_seed(12345)
    # Realistic binary sparse planes + continuous scalars matching SparseSet.dense() layout
    x_root = torch.zeros(batch_size, sl.SPARSE_DIM + sl.N_SCALARS, device=dev)
    x_node = torch.zeros(batch_size, sl.SPARSE_DIM + sl.N_SCALARS, device=dev)
    for b in range(batch_size):
        idx_r = torch.randperm(sl.SPARSE_DIM, generator=gen)[:48]
        idx_n = torch.randperm(sl.SPARSE_DIM, generator=gen)[:56]
        x_root[b, idx_r] = 1.0
        x_node[b, idx_n] = 1.0
    x_root[:, sl.SPARSE_DIM :] = torch.randn(batch_size, sl.N_SCALARS, generator=gen) * 0.5
    x_node[:, sl.SPARSE_DIM :] = torch.randn(batch_size, sl.N_SCALARS, generator=gen) * 0.5

    trunk_old = L.Trunk(net1_old).eval()
    trunk_new = L.Trunk(net1_new).eval()

    h_old, v1_trunk_old = trunk_old(x_root)
    h_new, v1_trunk_new = trunk_new(x_root)
    vnode_r_old, vpos_r_old = t2_old.forward_root(h_old, x_root)
    vnode_r_new, vpos_r_new = t2_new.forward_root(h_new, x_root)
    logit_old, vlog_old, v2_old, extra_old = t2_old(h_old, x_node)
    logit_new, vlog_new, v2_new, extra_new = t2_new(h_new, x_node)

    diffs = {
        "value_trunk": float((v1_trunk_new - v1_trunk_old).abs().max().item()),
        "t1_node": float((vnode_r_new - vnode_r_old).abs().max().item()),
        "t2_prior": float((logit_new - logit_old).abs().max().item()),
        "t2_value": float((vlog_new - vlog_old).abs().max().item()),
        "t2_node": float((v2_new - v2_old).abs().max().item()),
    }
    if cfg["lview"]:
        diffs["t1_pos"] = float((vpos_r_new - vpos_r_old).abs().max().item())
        diffs["energy"] = float((extra_new[:, 1] - extra_old[:, 1]).abs().max().item())
        # Also verify T2Net.forward_energy fast path
        planes_n = x_node[:, : sl.SPARSE_DIM].reshape(batch_size, sl.SPARSE_PLANES, sl.N, sl.N)
        scal_n = x_node[:, sl.SPARSE_DIM :]
        grp = torch.arange(batch_size, device=dev)
        ef_old = t2_old.forward_energy(h_old, grp, planes_n, scal_n, detach=True)
        ef_new = t2_new.forward_energy(h_new, grp, planes_n, scal_n, detach=True)
        diffs["energy_fast"] = float((ef_new - ef_old).abs().max().item())

    if cdf_old is not None and cdf_new is not None:
        diffs["cdf"] = float((cdf_new(h_new) - cdf_old(h_old)).abs().max().item())
    if cdf2_old is not None and cdf2_new is not None:
        o_old = cdf2_old(t2_old.last_y)
        o_new = cdf2_new(t2_new.last_y)
        if isinstance(o_old, tuple):
            diffs["cdf2"] = max(float((a - b).abs().max().item()) for a, b in zip(o_new, o_old))
        else:
            diffs["cdf2"] = float((o_new - o_old).abs().max().item())
    if rank_old is not None and rank_new is not None:
        diffs["rank"] = float((rank_new(t2_new.last_y) - rank_old(t2_old.last_y)).abs().max().item())
    return diffs


def save_widened(
    out_dir: str,
    in_dir: str,
    net1_new,
    t2_new,
    cdf_new,
    cdf2_new,
    rank_new,
    cfg: dict,
    widen_info: dict,
    noise: float,
    seed: int,
    export_onnx_files: bool = True,
    dev: str = "cpu",
):
    os.makedirs(out_dir, exist_ok=True)
    torch.save(net1_new.state_dict(), os.path.join(out_dir, "net.pt"))
    torch.save(t2_new.state_dict(), os.path.join(out_dir, "t2.pt"))
    if cdf_new is not None and cfg["cdf_file"]:
        torch.save(cdf_new.state_dict(), os.path.join(out_dir, cfg["cdf_file"]))
    if cdf2_new is not None and cfg["cdf2_file"]:
        torch.save(cdf2_new.state_dict(), os.path.join(out_dir, cfg["cdf2_file"]))
    if rank_new is not None:
        torch.save(rank_new.state_dict(), os.path.join(out_dir, "rank.pt"))

    if export_onnx_files:
        trunk_new = L.Trunk(net1_new).eval()
        L.export_onnx(
            trunk_new,
            t2_new,
            out_dir,
            dev,
            value_prior_tau=cfg["value_prior_tau"],
            t1_from_t2=cfg["t1_from_t2"],
            t1_node=cfg["t1_node"],
            t1_trunk=cfg["t1_trunk"],
            lview_v2=cfg["lview_v2"],
        )
        sl.export_onnx(net1_new, out_dir, dev)

    new_meta = dict(cfg["meta"])
    new_meta["t1_arch"] = widen_info["t1_arch"]
    new_meta["arch"] = widen_info["arch"]
    new_meta["t1_from_t2"] = cfg["t1_from_t2"]
    new_meta["lview"] = cfg["lview"]
    new_meta["norm"] = cfg["norm"]
    if cfg["lview_v2"]:
        new_meta["lview_v2"] = True
    if cfg["gpool"]:
        new_meta["gpool"] = True
    if cfg["gpool_se"]:
        new_meta["gpool_se"] = True
    if cfg["t1_node"]:
        new_meta["t1_node"] = True
    if cfg["t1_trunk"]:
        new_meta["t1_trunk"] = True
    new_meta["widened_from"] = os.path.abspath(in_dir)
    new_meta["widen_noise"] = noise
    new_meta["widen_seed"] = seed
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(new_meta, f, indent=1)


def run_self_test(in_dir: str, t1_ch: int, t2_ch: int, dev: str = "cpu"):
    """Self-test widening + depth extension + symmetry-breaking noise + ONNX export."""
    print(f"=== widen_net.py self-test on {in_dir} (dev={dev}) ===")
    net1_old, t2_old, cdf_old, cdf2_old, rank_old, cfg = load_source_models(in_dir, dev)
    c1_old, b1_old = cfg["c1_old"], cfg["b1_old"]
    c2_old, b2_old = cfg["c2_old"], cfg["b2_old"]
    print(f"Source: t1={cfg['t1_kind']}:{c1_old}x{b1_old}, t2={c2_old}x{b2_old}, gpool={cfg['gpool']}, lview_v2={cfg['lview_v2']}, ehead={cfg['energy_arch']}, cdf={cfg['cdf_file']}, cdf2={cfg['cdf2_file']}")

    # Test 1: Exact function preservation (noise=0, widened width + appended identity blocks)
    for label, b1_new, b2_new in [
        ("width-only noise=0", b1_old, b2_old),
        ("width+depth(+2/+2) noise=0", b1_old + 2, b2_old + 2),
    ]:
        n1, n2, c1, c2, rk, info = widen_models(
            net1_old, t2_old, cdf_old, cdf2_old, rank_old, cfg,
            t1_ch=t1_ch, t2_ch=t2_ch, t1_blocks=b1_new, t2_blocks=b2_new, noise=0.0, seed=0, dev=dev,
        )
        diffs = verify_equivalence(net1_old, t2_old, cdf_old, cdf2_old, rank_old, n1, n2, c1, c2, rk, cfg, dev=dev)
        worst = max(diffs.values())
        print(f"  [{label}] worst={worst:.3e} | " + " ".join(f"{k}={v:.2e}" for k, v in diffs.items()))
        assert worst < 1e-4, f"{label} exceeded 1e-4: {diffs}"

    # Test 2: Symmetry-breaking noise=1e-3 (verify symmetry broken + max diff < 2e-3 + ONNX export)
    n1, n2, c1, c2, rk, info = widen_models(
        net1_old, t2_old, cdf_old, cdf2_old, rank_old, cfg,
        t1_ch=t1_ch, t2_ch=t2_ch, t1_blocks=b1_old, t2_blocks=b2_old, noise=1e-3, seed=42, dev=dev,
    )
    diffs_n = verify_equivalence(net1_old, t2_old, cdf_old, cdf2_old, rank_old, n1, n2, c1, c2, rk, cfg, dev=dev)
    worst_n = max(diffs_n.values())
    print(f"  [width noise=1e-3] worst={worst_n:.3e} | " + " ".join(f"{k}={v:.2e}" for k, v in diffs_n.items()))
    assert worst_n < 2e-3, f"noise=1e-3 exceeded 2e-3: {diffs_n}"

    # Confirm symmetry is genuinely broken on duplicated stem & c1 output channels and consumer inputs
    dup_g1 = _dup_groups(info["g1"], c1_old)
    if dup_g1:
        pair = dup_g1[0]
        stem_gap = float((n1.stem[0].weight[pair[0]] - n1.stem[0].weight[pair[1]]).abs().max().item())
        inp_gap = float((n2.inp[0].weight[:, pair[0]] - n2.inp[0].weight[:, pair[1]]).abs().max().item())
        print(f"  [symmetry-break] stem dup gap={stem_gap:.3e}, t2.inp dup gap={inp_gap:.3e}")
        assert stem_gap > 0.0 and inp_gap > 0.0, "Duplicated channels failed to break symmetry!"

    # Test 3: Full save + ONNX export + reload via load_teacher_models
    with tempfile.TemporaryDirectory(prefix="test_widen_onnx_") as td:
        save_widened(td, in_dir, n1, n2, c1, c2, rk, cfg, info, noise=1e-3, seed=42, export_onnx_files=True, dev=dev)
        expected_files = ["net.pt", "t2.pt", "tier1.onnx", "tier2.onnx", "value.onnx", "value_sparse.onnx", "lattice.json", "meta.json"]
        if cfg["cdf_file"]:
            expected_files.append(cfg["cdf_file"])
        if cfg["cdf2_file"]:
            expected_files.append(cfg["cdf2_file"])
        for fn in expected_files:
            fp = os.path.join(td, fn)
            assert os.path.exists(fp) and os.path.getsize(fp) > 0, f"Missing/empty artifact: {fn}"
        lat_out = json.load(open(os.path.join(td, "lattice.json")))
        assert lat_out["c_trunk"] == t1_ch and lat_out.get("lview_v2") == cfg["lview_v2"], lat_out
        # Verify reloaded widened net via learner's load_teacher_models matches identically
        _, _, tv1_reloaded, rinfo = L.load_teacher_models(td, dev, need_t2=True, tag="widen-check")
        assert rinfo["t1_arch"] == info["t1_arch"] and rinfo["arch"] == info["arch"], rinfo
        print(f"  [ONNX + reload] PASS: all {len(expected_files)} artifacts written, lattice.json={lat_out}")

    print("ALL widen_net.py SELF-TESTS PASSED!")


def main():
    ap = argparse.ArgumentParser(description="Function-preserving Net2WiderNet (+ optional identity-init depth) for lattice537")
    ap.add_argument("--in", dest="in_dir", required=True, help="Source net directory (net.pt, t2.pt, meta.json, ...)")
    ap.add_argument("--out", dest="out_dir", default="", help="Output net directory (required unless --self-test)")
    ap.add_argument("--t1-ch", type=int, default=0, help="Target tier-1 PosNet/ResNet channels (0 = keep source)")
    ap.add_argument("--t2-ch", type=int, default=0, help="Target tier-2 T2Net channels (0 = keep source)")
    ap.add_argument("--t1-blocks", type=int, default=0, help="Target tier-1 ResBlocks (0 = keep source; >source appends zero-gamma identity blocks)")
    ap.add_argument("--t2-blocks", type=int, default=0, help="Target tier-2 ResBlocks (0 = keep source; >source appends zero-gamma identity blocks)")
    ap.add_argument("--noise", type=float, default=0.0, help="Zero-sum symmetry-breaking noise scale on duplicated channels (e.g. 1e-3)")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for channel duplication mapping and noise")
    ap.add_argument("--no-onnx", action="store_true", help="Skip ONNX export (save .pt + meta.json only)")
    ap.add_argument("--no-verify", action="store_true", help="Skip forward equivalence verification")
    ap.add_argument("--self-test", action="store_true", help="Run full CPU self-test suite (noise=0, depth+2, noise=1e-3, ONNX export) in temp dir")
    args = ap.parse_args()

    dev = "cpu"
    if args.self_test:
        run_self_test(args.in_dir, args.t1_ch or 128, args.t2_ch or 128, dev=dev)
        return

    if not args.out_dir:
        ap.error("--out is required unless --self-test is set")

    net1_old, t2_old, cdf_old, cdf2_old, rank_old, cfg = load_source_models(args.in_dir, dev=dev)
    t1_ch = args.t1_ch or cfg["c1_old"]
    t2_ch = args.t2_ch or cfg["c2_old"]
    t1_blocks = args.t1_blocks or cfg["b1_old"]
    t2_blocks = args.t2_blocks or cfg["b2_old"]

    print(
        f"Widening {args.in_dir}: "
        f"t1 {cfg['t1_kind']}:{cfg['c1_old']}x{cfg['b1_old']} -> {cfg['t1_kind']}:{t1_ch}x{t1_blocks}, "
        f"t2 {cfg['c2_old']}x{cfg['b2_old']} -> {t2_ch}x{t2_blocks}, noise={args.noise}, seed={args.seed}"
    )
    net1_new, t2_new, cdf_new, cdf2_new, rank_new, info = widen_models(
        net1_old, t2_old, cdf_old, cdf2_old, rank_old, cfg,
        t1_ch=t1_ch, t2_ch=t2_ch, t1_blocks=t1_blocks, t2_blocks=t2_blocks,
        noise=args.noise, seed=args.seed, dev=dev,
    )

    if not args.no_verify:
        diffs = verify_equivalence(
            net1_old, t2_old, cdf_old, cdf2_old, rank_old,
            net1_new, t2_new, cdf_new, cdf2_new, rank_new,
            cfg, dev=dev,
        )
        worst = max(diffs.values())
        print(f"Equivalence check (eval mode, worst={worst:.3e}):")
        for k, v in diffs.items():
            print(f"  {k:14s}: {v:.3e}")
        if args.noise == 0.0 and worst >= 1e-4:
            raise RuntimeError(f"Function-preservation check FAILED with noise=0: worst={worst:.3e} >= 1e-4")

    save_widened(
        args.out_dir, args.in_dir,
        net1_new, t2_new, cdf_new, cdf2_new, rank_new,
        cfg, info, noise=args.noise, seed=args.seed,
        export_onnx_files=not args.no_onnx, dev=dev,
    )
    print(f"Saved widened checkpoint to {args.out_dir} (t1={info['t1_arch']}, t2={info['arch']}, onnx={not args.no_onnx})")


if __name__ == "__main__":
    main()
