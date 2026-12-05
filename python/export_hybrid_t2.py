#!/usr/bin/env python3
"""Export a hybrid lattice net directory that keeps base's trunk, tier1.onnx,
and tier-2 value/v2 outputs bit-for-bit identical, while swapping tier-2 child
prior logits (--swap-logit, with optional temperature/blend) and/or tier-1
energy (--swap-energy) from a distilled t2.pt checkpoint.

Usage:
  MINIONS_N=7 python/.venv/bin/python python/export_hybrid_t2.py \
    --base data/models/minions/lattice537/nets/gen1356 \
    --distill data/models/minions/lattice537/policy/pdistill/visits/t2.pt \
    --out data/models/minions/lattice537/policy/nets/gen1356_t2pol_t10 \
    --swap-logit --logit-temp 1.0
"""
import argparse
import json
import os
import shutil
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L  # noqa: E402
import minions_policy_distill as D  # noqa: E402

assert L.SPARSE_PLANES == 26 and L.POS_PLANES == 14, (
    f"export_hybrid_t2.py expects SPARSE_PLANES=26, POS_PLANES=14; got ({L.SPARSE_PLANES}, {L.POS_PLANES})"
)


def stage_slot_mask(stages_csv, slots):
    """Return a [1, slots] float mask selecting which LV_SLOTS channels to swap."""
    if not stages_csv or stages_csv == "all":
        return None
    if slots not in L.VALID_LV_SLOTS:
        raise ValueError(f"--swap-stages requires lattice-view ({L.VALID_LV_SLOTS} slots), got {slots}")
    mask = torch.zeros(slots, dtype=torch.float32)
    ranges = {
        "fates": (L.LV_FATE_OFF, L.LV_FATE_OFF + 3),
        "moves": (L.LV_MOVE_OFF, L.LV_MOVE_OFF + 37),
        "spawns": (L.LV_SPAWN_OFF, L.LV_SPAWN_OFF + 6),
    }
    if slots >= L.LV_SLOTS:
        ranges["exile"] = (L.LV_EXILE_SLOT, L.LV_EXILE_SLOT + 1)
    for tok in stages_csv.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok not in ranges:
            raise ValueError(f"unknown stage '{tok}', expected subset of {','.join(ranges)} or all")
        a, b = ranges[tok]
        mask[a:b] = 1.0
    return mask.repeat(L.CELLS).unsqueeze(0)  # [1, CELLS * slots]


class Tier2HybridExport(nn.Module):
    def __init__(self, t2_base, t2_pol, swap_logit=False, swap_energy=False, logit_temp=1.0, logit_alpha=1.0, swap_stages="all"):
        super().__init__()
        self.t2_base = t2_base
        self.t2_pol = t2_pol
        self.swap_logit = swap_logit
        self.swap_energy = swap_energy
        self.logit_temp = float(logit_temp)
        self.logit_alpha = float(logit_alpha)
        sm = stage_slot_mask(swap_stages, t2_base.slots) if swap_logit else None
        if sm is not None:
            self.register_buffer("stage_mask", sm)
        else:
            self.stage_mask = None

    def forward(self, hs, hidx, nidx, nscal, kid):
        h = hs.index_select(0, hidx.long()).float()
        x = L.dense_x(nidx, nscal)
        logit_b, vlog_b, v2_b, extra_b = self.t2_base(h, x)
        logit_p, _, _, extra_p = self.t2_pol(h, x)
        if self.swap_logit:
            if self.logit_alpha < 1.0:
                logit_new = (1.0 - self.logit_alpha) * logit_b + self.logit_alpha * (logit_p / self.logit_temp)
            elif self.logit_temp != 1.0:
                logit_new = logit_p / self.logit_temp
            else:
                logit_new = logit_p
            if self.stage_mask is not None:
                logit = logit_b * (1.0 - self.stage_mask) + logit_new * self.stage_mask
            else:
                logit = logit_new
        else:
            logit = logit_b
        k = kid.long()
        out = (
            logit.reshape(-1).gather(0, k),
            torch.sigmoid(vlog_b.reshape(-1).gather(0, k)),
            torch.sigmoid(v2_b),
        )
        if self.t2_base.lview:
            en = extra_p[:, 1] if self.swap_energy else extra_b[:, 1]
            out = out + (en,)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--distill", required=True, help="path to distilled t2.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--swap-logit", action="store_true")
    ap.add_argument("--swap-energy", action="store_true")
    ap.add_argument("--logit-temp", type=float, default=1.0)
    ap.add_argument("--logit-alpha", type=float, default=1.0)
    ap.add_argument("--swap-stages", default="all", help="comma-separated subset of fates,moves,spawns (or all)")
    args = ap.parse_args()
    if not (args.swap_logit or args.swap_energy):
        sys.exit("specify --swap-logit and/or --swap-energy")

    dev = torch.device("cpu")
    trunk, t2_base, ch, meta = D.load_nets(args.base, dev)
    base_sp = int(meta.get("sparse_planes", L.LEGACY_SPARSE_PLANES))
    assert base_sp == L.SPARSE_PLANES, (
        f"--base {args.base} has sparse_planes={base_sp} != {L.SPARSE_PLANES}; "
        f"upgrade base with add_water_plane.py before copying tier1.onnx alongside a 26-plane tier2.onnx"
    )
    _, t2_pol, _, _ = D.load_nets(args.base, dev)
    ns = int(getattr(t2_base, "n_scalars", L.n_scalars_of(os.path.join(args.base, "net.pt"), default=L.N_SCALARS_S16)))
    lvs = int(t2_base.slots)
    sd_pol = L.translate_t2(
        torch.load(args.distill, map_location=dev),
        True,
        c_trunk=trunk.net.stem[0].out_channels,
        n_scalars=ns,
        lv_slots=lvs,
    )
    t2_pol.load_state_dict(sd_pol)
    trunk.eval()
    t2_base.eval()
    t2_pol.eval()

    os.makedirs(args.out, exist_ok=True)
    # Copy/symlink base files untouched (tier1.onnx, value*.onnx, lattice.json, meta.json, cdf.bin, trt caches for tier1)
    for fn in ["tier1.onnx", "value.onnx", "value_sparse.onnx", "lattice.json", "meta.json", "cdf.bin", "net.pt", "t2.pt"]:
        src = os.path.join(args.base, fn)
        dst = os.path.join(args.out, fn)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
    for dn in ["tier1.trt_cache", "tier1_cg.trt_cache", "value_sparse.trt_cache"]:
        src = os.path.abspath(os.path.join(args.base, dn))
        dst = os.path.join(args.out, dn)
        if os.path.isdir(src) and not os.path.exists(dst):
            os.symlink(src, dst)

    # Stamp matching n_scalars and lv_slots into output lattice.json so Rust gather stride matches tier2.onnx.
    lat_path = os.path.join(args.out, "lattice.json")
    lat = {}
    if os.path.exists(lat_path):
        with open(lat_path) as f:
            lat = json.load(f)
    lat["sparse_planes"] = L.SPARSE_PLANES
    lat["n_scalars"] = ns
    if t2_base.lview:
        lat["lview"] = True
        lat["lv_slots"] = lvs
    with open(lat_path, "w") as f:
        json.dump(lat, f)

    b, k = 64, 24
    c = trunk.net.stem[0].out_channels
    pad = torch.full((b, L.MAX_ACTIVE), L.SPARSE_DIM, dtype=torch.int32, device=dev)
    sc = torch.zeros(b, ns, device=dev)
    mod = Tier2HybridExport(
        t2_base, t2_pol,
        swap_logit=args.swap_logit,
        swap_energy=args.swap_energy,
        logit_temp=args.logit_temp,
        logit_alpha=args.logit_alpha,
        swap_stages=args.swap_stages,
    ).eval()
    out_onnx = os.path.join(args.out, "tier2.onnx")
    torch.onnx.export(
        mod,
        (
            torch.zeros(8, c, L.N, L.N, dtype=torch.float16, device=dev),
            torch.zeros(b, dtype=torch.int32, device=dev),
            pad,
            sc,
            torch.zeros(b * k, dtype=torch.int32, device=dev),
        ),
        out_onnx,
        input_names=["hs", "hidx", "nidx", "nscal", "kid"],
        output_names=["logit", "value", "v2"] + (["energy"] if t2_base.lview else []),
        dynamic_axes={
            "hs": {0: "u"},
            "hidx": {0: "b"},
            "nidx": {0: "b"},
            "nscal": {0: "b"},
            "kid": {0: "t"},
            "logit": {0: "t"},
            "value": {0: "t"},
            "v2": {0: "b"},
            "energy": {0: "b"},
        },
        opset_version=17,
        dynamo=False,
    )
    # Sanity check: verify value and v2 match base to 1e-6 on random inputs
    with torch.no_grad():
        hs = torch.randn(4, c, L.N, L.N).half()
        hidx = torch.randint(0, 4, (8,), dtype=torch.int32)
        nidx = torch.full((8, L.MAX_ACTIVE), L.SPARSE_DIM, dtype=torch.int32)
        nscal = torch.randn(8, ns)
        kid = torch.arange(8 * 10, dtype=torch.int32)
        ob = L.Tier2Export(t2_base).eval()(hs, hidx, nidx, nscal, kid)
        oh = mod(hs, hidx, nidx, nscal, kid)
        dv = (ob[1] - oh[1]).abs().max().item()
        dv2 = (ob[2] - oh[2]).abs().max().item()
        dl = (ob[0] - oh[0]).abs().max().item()
        de = (ob[3] - oh[3]).abs().max().item()
        assert dv < 1e-6 and dv2 < 1e-6, f"value drift: dv={dv} dv2={dv2}"
        print(f"exported {out_onnx}: dv={dv:.1e} dv2={dv2:.1e} d_logit={dl:.4f} d_energy={de:.4f}")


if __name__ == "__main__":
    main()
