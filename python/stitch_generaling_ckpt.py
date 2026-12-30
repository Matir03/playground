#!/usr/bin/env python3
"""Cross-stitch a Split-Global Generaling checkpoint from separate Board and Generaling tracks.

Boundary (exact 1:1 match with `lattice-match --a <board> --gen-net <gen>/gen_core.onnx`):
  - Board track (`--board`): `t0.pt`, `net.pt`, `t2.pt`, board ONNX engines
    (`t0.onnx`, `tier1_board.onnx`, `tier1_world_head.onnx`, `tier2.onnx`, `tier2_energy.onnx`),
    and their pre-built static TRT caches.
  - Generaling track (`--gen`): `gen.pt` (`GeneralingBundle`: `post_film`, `techline_enc`,
    `board_sum`, `board_agg`, `gen_t1`, `gen_t2`, `board_ebm`, `board_prop`), generaling ONNX
    engines (`gen_core.onnx`, `board_ebm.onnx`), and their pre-built static TRT caches.
  - Optimizer state (`opt.pt`): stitches AdamW moments per canonical `param_name`
    (`t0.*` / `net1.*` / `t2.*` from `--board`, `gen.*` from `--gen`), preserving
    `bn_stats_crc` from `--board` (exact because `GeneralingBundle` has zero BatchNorm).
"""
import argparse
import copy
import glob
import json
import os
import shutil
import sys
import torch

BOARD_REQUIRED_FILES = (
    "t0.pt",
    "net.pt",
    "t2.pt",
    "t0.onnx",
    "tier1_board.onnx",
    "tier1_world_head.onnx",
    "tier2.onnx",
    "tier2_energy.onnx",
    "lattice.json",
)

GEN_REQUIRED_FILES = (
    "gen.pt",
    "gen_core.onnx",
    "lattice.json",
)

GEN_OPTIONAL_FILES = ("board_ebm.onnx",)

BOARD_TRT_PREFIXES = (
    "t0_",
    "tier1_board_",
    "tier1_world_head_",
    "tier2_",
    "tier2_energy_",
)

GEN_TRT_PREFIXES = (
    "gen_core_",
    "board_ebm_",
)

SCHEMA_KEYS = (
    "t1_split_global",
    "generaling_enabled",
    "arb_roster",
    "spells_enabled",
    "c_trunk",
    "c_hs",
    "d_unit",
    "lv_slots",
    "n_global_scalars",
    "film_dim",
    "ctx_dim",
    "b_max",
    "dur_feat_dim",
    "flags_dim",
)

OPT_COMPAT_MATCH_KEYS = (
    "version",
    "no_decay_1d",
    "t2_per_record_norm",
    "stage_weights",
    "freeze_trunk",
    "energy_only",
)


def _load_lattice_json(ckpt_dir):
    path = os.path.join(ckpt_dir, "lattice.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing lattice.json in {ckpt_dir}")
    with open(path) as f:
        return json.load(f)


def _validate_dirs(board_dir, gen_dir):
    for req in BOARD_REQUIRED_FILES:
        fp = os.path.join(board_dir, req)
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"Board checkpoint {board_dir} missing {req}")
    for req in GEN_REQUIRED_FILES:
        fp = os.path.join(gen_dir, req)
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"Generaling checkpoint {gen_dir} missing {req}")
    lb = _load_lattice_json(board_dir)
    lg = _load_lattice_json(gen_dir)
    if not (lb.get("t1_split_global") and lb.get("generaling_enabled") and lb.get("arb_roster")):
        raise ValueError(f"Board checkpoint {board_dir} is not a split-global generaling checkpoint")
    if not (lg.get("t1_split_global") and lg.get("generaling_enabled") and lg.get("arb_roster")):
        raise ValueError(f"Generaling checkpoint {gen_dir} is not a split-global generaling checkpoint")
    mismatches = []
    for k in SCHEMA_KEYS:
        if lb.get(k) != lg.get(k):
            mismatches.append(f"{k}: board={lb.get(k)!r} vs gen={lg.get(k)!r}")
    if mismatches:
        raise ValueError("Incompatible checkpoint schemas for cross-stitch: " + "; ".join(mismatches))
    return lb, lg


def _index_opt_state_by_name(payload):
    compat = payload.get("compat") or {}
    sd = payload.get("state_dict") or {}
    pnames_groups = compat.get("param_names")
    shapes_groups = compat.get("group_shapes")
    pgs = sd.get("param_groups")
    state_map = sd.get("state")
    if not (pnames_groups and shapes_groups and pgs and isinstance(state_map, dict)):
        return None
    if len(pnames_groups) != len(pgs) or len(shapes_groups) != len(pgs):
        return None
    by_name = {}
    for pnames, shapes, pg in zip(pnames_groups, shapes_groups, pgs):
        pids = pg.get("params", ())
        if not (len(pnames) == len(shapes) == len(pids)):
            return None
        for name, shape, pid in zip(pnames, shapes, pids):
            by_name[name] = (tuple(shape), state_map.get(pid))
    return by_name


def stitch_opt_payload(board_opt_path, gen_opt_path):
    """Stitch `opt.pt` AdamW moments by canonical param name (`t0/net1/t2` from board, `gen.*` from gen).

    Returns `(stitched_payload, summary_str)` or `(None, reason_str)` if warm stitching is skipped.
    """
    if not (os.path.isfile(board_opt_path) and os.path.isfile(gen_opt_path)):
        return None, "missing opt.pt in board or gen dir"
    ob = torch.load(board_opt_path, map_location="cpu", weights_only=False)
    og = torch.load(gen_opt_path, map_location="cpu", weights_only=False)
    cb = ob.get("compat") or {}
    cg = og.get("compat") or {}
    for k in OPT_COMPAT_MATCH_KEYS:
        if cb.get(k) != cg.get(k):
            return None, f"opt.pt compat mismatch on {k} ({cb.get(k)!r} vs {cg.get(k)!r})"
    gen_by_name = _index_opt_state_by_name(og)
    board_by_name = _index_opt_state_by_name(ob)
    if gen_by_name is None or board_by_name is None:
        return None, "malformed opt.pt param_names/state_dict"

    stitched = copy.deepcopy(ob)
    st_state = stitched["state_dict"]["state"]
    pnames_groups = stitched["compat"]["param_names"]
    shapes_groups = stitched["compat"]["group_shapes"]
    pgs = stitched["state_dict"]["param_groups"]

    n_board = 0
    n_gen = 0
    for pnames, shapes, pg in zip(pnames_groups, shapes_groups, pgs):
        for name, shape, pid in zip(pnames, shapes, pg["params"]):
            if name.startswith("gen."):
                g_entry = gen_by_name.get(name)
                if g_entry is None:
                    return None, f"gen opt.pt missing param {name}"
                g_shape, g_st = g_entry
                if tuple(g_shape) != tuple(shape):
                    return None, f"gen opt.pt shape mismatch for {name}: {g_shape} vs {shape}"
                if g_st is None:
                    st_state.pop(pid, None)
                else:
                    st_state[pid] = copy.deepcopy(g_st)
                n_gen += 1
            else:
                n_board += 1

    # Preserve exact `bn_stats_crc` from board_dir (`GeneralingBundle` has zero BatchNorm).
    # Keep `lr` from the more recent checkpoint (gen_dir) if present so logs stay accurate.
    if cg.get("lr") is not None:
        stitched["compat"]["lr"] = cg["lr"]
    return stitched, f"stitched opt.pt ({n_board} board params + {n_gen} gen params, bn_stats_crc={cb.get('bn_stats_crc')})"


def _copy_trt_caches(src_dir, dst_dir, prefixes):
    copied = 0
    for entry in sorted(glob.glob(os.path.join(src_dir, "*.trt_cache"))):
        base = os.path.basename(entry)
        if any(base.startswith(p) for p in prefixes):
            dst = os.path.join(dst_dir, base)
            if os.path.isdir(entry):
                shutil.copytree(entry, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(entry, dst)
            copied += 1
    return copied


def stitch_checkpoint(board_dir, gen_dir, out_dir, copy_trt_caches=True):
    board_dir = os.path.abspath(board_dir)
    gen_dir = os.path.abspath(gen_dir)
    out_dir = os.path.abspath(out_dir)
    _validate_dirs(board_dir, gen_dir)

    tmp_dir = out_dir + ".tmp"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir, exist_ok=True)

    try:
        for fn in BOARD_REQUIRED_FILES:
            shutil.copy2(os.path.join(board_dir, fn), os.path.join(tmp_dir, fn))
        for fn in ("gen.pt", "gen_core.onnx"):
            shutil.copy2(os.path.join(gen_dir, fn), os.path.join(tmp_dir, fn))
        for fn in GEN_OPTIONAL_FILES:
            src = os.path.join(gen_dir, fn)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(tmp_dir, fn))

        n_b_trt = n_g_trt = 0
        if copy_trt_caches:
            n_b_trt = _copy_trt_caches(board_dir, tmp_dir, BOARD_TRT_PREFIXES)
            n_g_trt = _copy_trt_caches(gen_dir, tmp_dir, GEN_TRT_PREFIXES)

        opt_payload, opt_msg = stitch_opt_payload(
            os.path.join(board_dir, "opt.pt"),
            os.path.join(gen_dir, "opt.pt"),
        )
        if opt_payload is not None:
            torch.save(opt_payload, os.path.join(tmp_dir, "opt.pt"))

        meta = {}
        b_meta_path = os.path.join(board_dir, "meta.json")
        if os.path.isfile(b_meta_path):
            with open(b_meta_path) as f:
                meta = json.load(f)
        g_meta = {}
        g_meta_path = os.path.join(gen_dir, "meta.json")
        if os.path.isfile(g_meta_path):
            with open(g_meta_path) as f:
                g_meta = json.load(f)
        meta["stitched_from"] = {
            "board": os.path.basename(board_dir),
            "board_path": board_dir,
            "gen": os.path.basename(gen_dir),
            "gen_path": gen_dir,
            "opt_stitched": opt_payload is not None,
            "opt_note": opt_msg,
            "board_trt_caches": n_b_trt,
            "gen_trt_caches": n_g_trt,
            "gen_holdout": g_meta.get("holdout"),
            "gen_fixed_holdout": g_meta.get("fixed_holdout"),
        }
        with open(os.path.join(tmp_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)

        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        os.replace(tmp_dir, out_dir)
    except Exception:
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)
        raise

    return {
        "out": out_dir,
        "board": os.path.basename(board_dir),
        "gen": os.path.basename(gen_dir),
        "opt_stitched": opt_payload is not None,
        "opt_note": opt_msg,
        "board_trt_caches": n_b_trt,
        "gen_trt_caches": n_g_trt,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cross-stitch board track and generaling track checkpoints")
    ap.add_argument("--board", required=True, help="Board-track checkpoint directory (t0/net/t2)")
    ap.add_argument("--gen", required=True, help="Generaling-track checkpoint directory (gen.pt/gen_core.onnx/board_ebm.onnx)")
    ap.add_argument("--out", required=True, help="Output stitched checkpoint directory")
    ap.add_argument("--no-trt-caches", action="store_true", help="Do not copy pre-built *.trt_cache dirs")
    args = ap.parse_args(argv)
    info = stitch_checkpoint(args.board, args.gen, args.out, copy_trt_caches=not args.no_trt_caches)
    print(
        f"stitched {info['out']} <= board={info['board']} + gen={info['gen']} "
        f"({info['opt_note']}, trt_caches={info['board_trt_caches']}+{info['gen_trt_caches']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
