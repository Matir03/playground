"""Nets for the turn-lattice search (docs/minions-lattice.md).

Tier 1 is the steps-mode ResNet (minions_steps_learner.py, `res:CxB`): its
stem + blocks are the trunk, emitting a C x 7 x 7 image of the turn start,
and its value head is the tier-1 value. Tier-1 records (`lattice-gen` output
`t1/`) are steps-format, so the steps learner trains it unchanged.

Tier 2 (this script) is a small net reading the trunk's image of the turn
start plus the lattice node's own feature planes (the steps view without the
`next` plane). Per cell it emits prior logits and value logits over 37
slots -- the choice of whatever variable sits on that cell: a fate code, a
move offset, a spawn's unit code -- and one scalar value for the node.

Training (`--data`: `lattice-gen` output dirs, reading `t2/`):
  prior   cross-entropy, per record and cell, between the softmax over that
          cell's offered slots and its children's visit shares
  values  BCE of each child's value against its mean value in the search
  node    BCE of the node value against the node's mean value
  t1      BCE of the tier-1 value against the tier-1 search value (`t1/`)
trained jointly: the tier-2 losses train the trunk too, so the trunk learns
from the (many more) tier-2 records. `--freeze-trunk` trains tier 2 alone on
a fixed tier 1. Tier 1 starts from `--t1` (a steps net.pt) or random weights.

Export (`--out`), two graphs so the trunk runs once per turn start:
  tier1.onnx  ridx [B,96] int32, rscal [B,16] (the turn start)
              -> v1 [B] tier-1 value, h [B,C,7,7] fp16 trunk image
  tier2.onnx  h [B,C,7,7] fp16, nidx [B,96] int32, nscal [B,16] (the node),
              kid [T] int32 (row * 49*37 + cell * 37 + slot, all rows' children)
              -> logit [T] prior logits, value [T] child values, v2 [B]
  lattice.json  {"c_trunk": C}
plus net.pt / t2.pt and the tier-1 net alone as a steps value net
(value.onnx, value_sparse.onnx).
"""

import argparse
import copy
import glob
import json
import os
import sys
import time

import numpy as np

# Energy batches vary in size (children per group), which fragments the
# caching allocator: gen 960 OOMed under its 4.8 GB cap with 0.83 GB reserved
# but unusable (2026-10-14). Expandable segments grow in place instead.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn as nn
import torch.nn.functional as F

from minions_steps_learner import (
    CELLS,
    MAX_ACTIVE,
    N,
    N_SCALARS,
    SPARSE_DIM,
    SPARSE_PLANES,
    ResBlock,
    TfBlock,
    init_trunk,
    norm2d,
    ResNet,
    SparseSet,
    build,
    load_chunks,
)
from minions_steps_learner import export_onnx as steps_export_onnx

SLOTS = 37
# The lattice view (lview.rs, `--lview`): original position plus decisions,
# and per-cell output slots in separate ranges per kind of variable.
LV_FATE_OFF, LV_MOVE_OFF, LV_SPAWN_OFF, LV_SLOTS = 0, 3, 40, 46
E_DTYPE_V1 = np.dtype(
    [
        ("kind", "u1"),  # 0: a turn start (opens a group), 1: one of its tier-1 children
        ("n_active", "u1"),
        ("pad", "<u2"),
        ("visits", "<f4"),
        ("active", "<u2", (MAX_ACTIVE,)),
        ("scalars", "<f4", (N_SCALARS,)),
    ]
)
# Version 2 (2026-10-07): also each child's searched value and static value
# for the turn start's mover, and its tier-1 prior (a turn start: its own
# searched value, NaN, 1).
E_DTYPE = np.dtype(
    [
        ("kind", "u1"),
        ("n_active", "u1"),
        ("pad", "<u2"),
        ("visits", "<f4"),
        ("q", "<f4"),
        ("sv", "<f4"),
        ("prior", "<f4"),
        ("active", "<u2", (MAX_ACTIVE,)),
        ("scalars", "<f4", (N_SCALARS,)),
    ]
)
T2_REC_BYTES = 16 + 4 * MAX_ACTIVE + 8 * N_SCALARS  # 528 at 7x7
T2_KID_BYTES = 12

T2_DTYPE = np.dtype(
    [
        ("rn", "u1"),
        ("nn", "u1"),
        ("stage", "u1"),
        # 1: the values average sink returns only (-1 = no target); 0: older
        # records, whose values averaged every visit (intermediate ones too).
        ("sink", "u1"),
        ("kids", "<u2"),
        ("turn", "<u2"),
        ("n", "<f4"),
        ("q", "<f4"),
        ("ract", "<u2", (MAX_ACTIVE,)),
        ("rscal", "<f4", (N_SCALARS,)),
        ("nact", "<u2", (MAX_ACTIVE,)),
        ("nscal", "<f4", (N_SCALARS,)),
    ]
)
assert T2_DTYPE.itemsize == T2_REC_BYTES
KID_DTYPE = np.dtype([("cell", "u1"), ("slot", "u1"), ("pad", "<u2"), ("n", "<f4"), ("q", "<f4")])
assert KID_DTYPE.itemsize == T2_KID_BYTES


OLD_DTYPE = np.dtype(
    [
        ("rn", "u1"),
        ("nn", "u1"),
        ("pad", "<u2"),
        ("ract", "<u2", (MAX_ACTIVE,)),
        ("rscal", "<f4", (N_SCALARS,)),
        ("nact", "<u2", (MAX_ACTIVE,)),
        ("nscal", "<f4", (N_SCALARS,)),
    ]
)


def read_chunk(path, magic, dtype):
    with open(path, "rb") as f:
        head = f.read(16)
        assert head[:4] == magic, (path, head[:4])
        count, rec = np.frombuffer(head[8:16], "<u4")
        assert rec == dtype.itemsize, (path, rec)
        return np.frombuffer(f.read(), dtype, count=count)


# Per record of the last load_t2 call: from a t2h/ (harvested) chunk.
LOAD_T2_HARVESTED = np.zeros(0, bool)
# Per record of the last load_t2 call: its rank targets (lattice-gen --rank-visits, `.rank` side files of t2r/: the
# searched values of the turns found below the node, descending; NaN beyond those), or None if no chunk had any.
RANKS = 512
RANK_DTYPE = np.dtype([("m", "<u4"), ("v", "<f4", (RANKS,))])
LOAD_T2_RANKS = None
# Per kid of the last load_t2 call: k-th birth CDF targets (lattice-gen --kth-cdf, `.kth` side files of t2c/): the
# first KTH_BIRTHS turns found through the kid, each (location, scale, static) on the logit scale; NaN padded.
KTH_BIRTHS = 8
KTH_DTYPE = np.dtype([("t", "<f2", (KTH_BIRTHS, 3))])
LOAD_T2_KTH = None


def load_t2(dirs, old=False, sub="t2", min_turns=0, drop_t2h_kids=False):
    """Records and kids from each dir's `sub` (t2/, t2m/: rooted records
    with mean targets, t2b/: back-filled from tier 1); with `old`, only chunks with `.old` side files
    (--teacher-view) and those too."""
    global LOAD_T2_HARVESTED, LOAD_T2_RANKS, LOAD_T2_KTH
    recs, kids, olds, harv, ranks, kths = [], [], [], [], [], []
    # A comma list (e.g. "t2,t2b") reads each; dirs without one skip it.
    paths = [p for d in dirs for sb in sub.split(",") for p in sorted(glob.glob(os.path.join(d, sb, "chunk_*.bin")))]
    for p in paths:
        if old and not os.path.exists(p[:-4] + ".old"):
            continue
        r = read_chunk(p, b"MLT2", T2_DTYPE)
        k = read_chunk(p[:-4] + ".kids", b"MLTK", KID_DTYPE)
        assert int(r["kids"].sum()) == len(k), p
        if min_turns and os.path.basename(os.path.dirname(p)) == "t2h":
            # Harvested records: the number of turns behind the value sits in
            # each kid's pad high byte (lattice-gen kid_tag2); keep those with
            # at least min_turns (few explored completions = a lower bound).
            nk = r["kids"].astype(np.int64)
            off = np.cumsum(nk) - nk
            keep = (k["pad"][off].astype(np.int64) >> 8) >= min_turns
            r, k = r[keep], k[np.repeat(keep, nk)]
        if drop_t2h_kids and os.path.basename(os.path.dirname(p)) == "t2h":
            # Harvested kid targets off: those records train node values only.
            k = k.copy()
            k["q"] = -1
        rk = p[:-4] + ".rank"
        if os.path.exists(rk):
            rr = read_chunk(rk, b"MLTR", RANK_DTYPE)
            assert len(rr) == len(r), p
            ranks.append(rr["v"].astype(np.float16))
        else:
            ranks.append(None)
        kt = p[:-4] + ".kth"
        if os.path.exists(kt):
            kk = read_chunk(kt, b"MLTC", KTH_DTYPE)
            assert len(kk) == len(k), (p, len(kk), len(k))
            kths.append(kk["t"])
        else:
            kths.append(None)
        recs.append(r)
        kids.append(k)
        harv.append(np.full(len(r), os.path.basename(os.path.dirname(p)) == "t2h"))
        if old:
            o = read_chunk(p[:-4] + ".old", b"MLTO", OLD_DTYPE)
            assert len(o) == len(r), p
            olds.append(o)
    LOAD_T2_HARVESTED = np.concatenate(harv) if harv else np.zeros(0, bool)
    LOAD_T2_KTH = None
    if any(x is not None for x in kths):
        LOAD_T2_KTH = np.concatenate([x if x is not None else np.full((len(kk_), KTH_BIRTHS, 3), np.nan, np.float16) for x, kk_ in zip(kths, kids)])
    LOAD_T2_RANKS = None
    if any(x is not None for x in ranks):
        LOAD_T2_RANKS = np.concatenate([x if x is not None else np.full((len(r), RANKS), np.nan, np.float16) for x, r in zip(ranks, recs)])
    if old:
        return np.concatenate(recs), np.concatenate(kids), np.concatenate(olds)
    return np.concatenate(recs), np.concatenate(kids)


# The trunk's input is a full-turn position only (2026-10-04, the user's
# call): unit and graveyard planes (steps.rs P_UNITS..P_GRAVE) and the
# position scalars (money, reinforcements, turns left: scalars 0..12), plus
# one constant plane. Decision planes and stage flags -- partial turns --
# are not part of it; they reach tier 2 only, on top of the trunk.
POS_PLANES = 13
POS_SCALARS = 13
P_NEXT = 16


class PosNet(ResNet):
    """The steps ResNet on full-turn positions: reads the steps feature
    layout but only its position channels."""

    def __init__(self, ch, blocks):
        super().__init__(ch, blocks)
        self.stem = nn.Sequential(
            nn.Conv2d(POS_PLANES + POS_SCALARS + 1, ch, 3, padding=1, bias=False), norm2d(ch), nn.ReLU()
        )

    def inputs(self, x):
        b = x.shape[0]
        planes = x[:, :SPARSE_DIM].reshape(b, SPARSE_PLANES, N, N)[:, :POS_PLANES]
        sc = x[:, SPARSE_DIM : SPARSE_DIM + POS_SCALARS].reshape(b, POS_SCALARS, 1, 1).expand(b, POS_SCALARS, N, N)
        return torch.cat([planes, sc, torch.ones(b, 1, N, N, device=x.device, dtype=x.dtype)], 1)

    def forward(self, x):
        return self.head(self.blocks(self.stem(self.inputs(x))))


def pos_from_res(sd):
    """A steps ResNet's weights for a PosNet: the stem keeps the position
    channels, and the constant plane takes the turn-start stage flag
    (fates, scalar 13), so turn starts read as before but for the `next`
    marker, which is dropped."""
    w = sd["stem.0.weight"]
    if w.shape[1] == POS_PLANES + POS_SCALARS + 1:
        return sd
    assert w.shape[1] == SPARSE_PLANES + N_SCALARS, w.shape
    sd = dict(sd)
    sd["stem.0.weight"] = torch.cat(
        [w[:, :POS_PLANES], w[:, SPARSE_PLANES : SPARSE_PLANES + POS_SCALARS], w[:, SPARSE_PLANES + 13 : SPARSE_PLANES + 14]], 1
    )
    return sd


def load_lenient(m, sd, what):
    """Load a checkpoint that may predate --gpool: only global-pooling weights may be missing (they start at zero,
    so the net computes what it did)."""
    missing = [k for k in m.state_dict() if k not in sd]
    assert all(".gp." in k for k in missing), (what, [k for k in missing if ".gp." not in k][:5])
    m.load_state_dict(sd, strict=not missing)
    if missing:
        print(f"{what}: {len(missing)} global-pooling tensors start at zero")


def norm_of(path):
    """The --norm a checkpoint was trained with (its dir's meta.json; "bn" before 2026-10-28)."""
    m = os.path.join(os.path.dirname(path), "meta.json") if path else ""
    return json.load(open(m)).get("norm", "bn") if m and os.path.exists(m) else "bn"


def has_gpool(path):
    return bool(path) and os.path.exists(path) and any(".gp." in k for k in torch.load(path, map_location="cpu"))


def lview_v2_of(path):
    """Whether a checkpoint uses lview_v2 encoding (its dir's meta.json or lattice.json)."""
    if not path:
        return False
    d = os.path.dirname(path)
    for fn in ("meta.json", "lattice.json"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            with open(p) as f:
                if json.load(f).get("lview_v2"):
                    return True
    return False


# Exact V1-dead input channels activated by lview_v2 (1-to-1 with crates/games/minions/src/lview.rs):
# - plane 24: LV_SPAWN_SKIP (decided spawn == 0)
# - sc[3, 6, 8, 11]: 4 persistent reinforcement slots (Skeleton=slot 1, Ghost=slot 4 for mover & opp),
#   repurposed in lview_v2 for net-worth diff, mover/opp necro escapes, and graveyard diff
# - sc[13, 14, 15]: Stage::Moves flag, Stage::Spawns flag, remaining undecided spawn cells / 10
V2_DEAD_PLANES = (24,)
V2_DEAD_POS_SCALARS = (3, 6, 8, 11)
V2_DEAD_EXTRA_SCALARS = (13, 14, 15)
V2_DEAD_ALL_SCALARS = V2_DEAD_POS_SCALARS + V2_DEAD_EXTRA_SCALARS


def t2_dead_input_indices(c_trunk):
    """Input channel indices in T2Net.inp[0].weight corresponding to V1-dead lview_v2 channels."""
    return [c_trunk + p for p in V2_DEAD_PLANES] + [c_trunk + SPARSE_PLANES + s for s in V2_DEAD_ALL_SCALARS]


def net1_dead_input_indices(net1):
    """Input channel indices in net1.stem[0].weight corresponding to V1-dead lview_v2 channels."""
    if isinstance(net1, PosNet):
        return [POS_PLANES + s for s in V2_DEAD_POS_SCALARS]
    return list(V2_DEAD_PLANES) + [SPARSE_PLANES + s for s in V2_DEAD_ALL_SCALARS]


def zero_v2_dead_channels(net1=None, t2=None, c_trunk=None):
    """Zero V1-dead lview_v2 input columns in net1.stem[0].weight and/or t2.inp[0].weight."""
    info = {}
    with torch.no_grad():
        if net1 is not None and hasattr(net1, "stem"):
            cols = net1_dead_input_indices(net1)
            w = net1.stem[0].weight
            before = {c: float(w[:, c].norm().item()) for c in cols}
            w[:, cols] = 0.0
            after = {c: float(w[:, c].norm().item()) for c in cols}
            info["net1_cols"] = cols
            info["net1_norm_before"] = before
            info["net1_norm_after"] = after
        if t2 is not None:
            ct = c_trunk if c_trunk is not None else (t2.inp[0].weight.shape[1] - SPARSE_PLANES - N_SCALARS)
            cols = t2_dead_input_indices(ct)
            w = t2.inp[0].weight
            before = {c: float(w[:, c].norm().item()) for c in cols}
            w[:, cols] = 0.0
            after = {c: float(w[:, c].norm().item()) for c in cols}
            info["t2_cols"] = cols
            info["t2_norm_before"] = before
            info["t2_norm_after"] = after
    return info


def parse_arch(arch):
    """"CHxBLOCKS" (ResBlocks) or "CHxBLOCKS:tfHEADS" (TfBlocks with that many heads) -> (ch, blocks, heads; 0 = ResNet)."""
    body, _, kind = arch.partition(":")
    ch, blocks = (int(v) for v in body.split("x"))
    heads = int(kind[2:]) if kind.startswith("tf") else 0
    assert kind == "" or heads > 0, arch
    return ch, blocks, heads


def build_t1(arch):
    if arch.startswith("pos:"):
        ch, blocks, heads = parse_arch(arch[4:])
        net = PosNet(ch, blocks)
        if heads:
            net.blocks = init_trunk(nn.Sequential(*[TfBlock(ch, heads) for _ in range(blocks)]), ch)
        return net
    return build(arch)


def turn_records(r1):
    """Tier-1 records of turn starts only: older generations also wrote
    mid-turn records (decision planes or a later stage)."""
    plane = r1["active"].astype(np.int64) // CELLS
    live = np.arange(MAX_ACTIVE)[None, :] < r1["n_active"][:, None]
    dec = live & (plane >= POS_PLANES) & (plane != P_NEXT)
    return (r1["stage"] == 0) & ~dec.any(1)


def dense(act, cnt, scal):
    """Sparse feature rows -> dense [B, 1241] on act's device."""
    b = act.shape[0]
    slots = torch.arange(MAX_ACTIVE, device=act.device)[None, :]
    a = act.long().masked_fill(slots >= cnt[:, None].long(), SPARSE_DIM)
    x = torch.zeros(b, SPARSE_DIM + 1, device=act.device)
    x.scatter_(1, a, 1.0)
    return torch.cat([x[:, :SPARSE_DIM], scal], 1)


def planes_of(x):
    b = x.shape[0]
    p = x[:, :SPARSE_DIM].reshape(b, SPARSE_PLANES, N, N)
    s = x[:, SPARSE_DIM:].reshape(b, N_SCALARS, 1, 1).expand(b, N_SCALARS, N, N)
    return torch.cat([p, s], 1)


class Trunk(nn.Module):
    """The steps ResNet split: trunk image and value logit."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        inp = self.net.inputs(x) if hasattr(self.net, "inputs") else planes_of(x)
        h = self.net.blocks(self.net.stem(inp))
        return h, self.net.head(h)


class T2Net(nn.Module):
    def __init__(self, c_trunk, ch, blocks, lview=False, heads=0):
        super().__init__()
        self.lview = lview
        self.slots = SLOTS = LV_SLOTS if lview else globals()["SLOTS"]
        # Scalar outputs: the node value; with --lview also the input
        # position's value (tier 1) and the energy of a complete turn.
        self.n_scalar = 3 if lview else 1
        self.inp = nn.Sequential(
            nn.Conv2d(c_trunk + SPARSE_PLANES + N_SCALARS, ch, 1, bias=False), norm2d(ch), nn.ReLU()
        )
        self.blocks = init_trunk(nn.Sequential(*[TfBlock(ch, heads) if heads else ResBlock(ch) for _ in range(blocks)]), ch)
        self.kid = nn.Conv2d(ch, 2 * SLOTS, 1)
        self.vconv = nn.Sequential(nn.Conv2d(ch, 4, 1, bias=False), norm2d(4), nn.ReLU())
        self.vfc = nn.Sequential(nn.Linear(4 * CELLS, 64), nn.ReLU(), nn.Linear(64, self.n_scalar))
        # --lview: the energy's own head (vfc's third output is unused), so
        # it can be trained alone (--energy-only) without moving the values.
        if lview:
            self.ehead = nn.Sequential(
                nn.Conv2d(ch, 4, 1, bias=False), norm2d(4), nn.ReLU(), nn.Flatten(), nn.Linear(4 * CELLS, 64), nn.ReLU(), nn.Linear(64, 1)
            )
        # Start from uniform priors.
        nn.init.zeros_(self.kid.weight[:SLOTS])
        nn.init.zeros_(self.kid.bias[:SLOTS])

    def forward(self, h, x):
        """h: trunk image [B, C, 7, 7]; x: the node's dense features. Returns
        per-(cell, slot) logits and value logits, flattened as cell * slots +
        slot, the node's value logit and the other scalar outputs [B, 0 or 2]
        (position value logit, energy)."""
        SLOTS = self.slots
        y = self.blocks(self.inp(torch.cat([h, planes_of(x)], 1)))
        # For heads that read the block features after the fact (--cdf2).
        self.last_y = y
        out = self.kid(y)  # [B, 2 * slots, 7, 7]
        b = out.shape[0]
        logit = out[:, :SLOTS].reshape(b, SLOTS, CELLS).transpose(1, 2).reshape(b, CELLS * SLOTS)
        vlog = out[:, SLOTS:].reshape(b, SLOTS, CELLS).transpose(1, 2).reshape(b, CELLS * SLOTS)
        sv = self.vfc(self.vconv(y).flatten(1))
        if self.lview:
            sv = torch.cat([sv[:, :2], self.ehead(y)], 1)
        return logit, vlog, sv[:, 0], sv[:, 1:]


def translate_t2(sd, lview):
    """Old (37 shared slots, one scalar) tier-2 weights as an --lview head's
    starting point: each kind's slot range takes the old slots, the position
    value starts as the old node value (what tier 1 read with --t1-from-t2),
    the energy at zero, and the input planes as near their old meaning as
    there is (the decision planes differ; distillation retrains them).
    Lattice-view weights from before the energy had its own head get one
    copied from the value head's layers and its energy output (same outputs)."""
    if lview and sd["kid.weight"].shape[0] == 2 * LV_SLOTS:
        return with_ehead(sd)
    if not lview:
        return sd
    sd = dict(sd)
    for k in ("kid.weight", "kid.bias"):
        w = sd[k]
        new = torch.zeros((2 * LV_SLOTS,) + w.shape[1:], dtype=w.dtype, device=w.device)
        for half in range(2):
            o, n = half * SLOTS, half * LV_SLOTS
            new[n + LV_FATE_OFF : n + LV_FATE_OFF + 3] = w[o : o + 3]
            new[n + LV_MOVE_OFF : n + LV_MOVE_OFF + 37] = w[o : o + 37]
            new[n + LV_SPAWN_OFF : n + LV_SPAWN_OFF + 6] = w[o : o + 6]
        sd[k] = new
    w, bias = sd["vfc.2.weight"], sd["vfc.2.bias"]
    sd["vfc.2.weight"] = torch.cat([w, w, torch.zeros_like(w)], 0)
    sd["vfc.2.bias"] = torch.cat([bias, bias, torch.zeros_like(bias)], 0)
    w = sd["inp.0.weight"]
    c = w.shape[1] - SPARSE_PLANES - N_SCALARS
    old = lambda p: w[:, c + p]
    new = w.clone()
    # Old: 13 decided friend (at its destination), 14 decided enemy, 15
    # decided spawn, 16 next, 17 killed, 18 unsummoned, 19..24 gone units.
    # New: 13..16 fate stay/killed/unsummoned, 16 decided friend (origin),
    # 17..23 final friendly units, 23 the final unit is a spawn.
    new[:, c + 13] = old(14)
    new[:, c + 14] = old(14) + old(17)
    new[:, c + 15] = old(14) + old(18)
    new[:, c + 16] = 0
    for u in range(6):
        new[:, c + 17 + u] = old(13) + old(u)
    new[:, c + 23] = old(15)
    new[:, c + 24] = 0
    sd["inp.0.weight"] = new
    return with_ehead(sd)


def with_ehead(sd):
    """`T2Net.ehead` for --lview weights without one: the value head's conv,
    BatchNorm and hidden layer, and the energy row of its output layer."""
    if "ehead.0.weight" in sd:
        return sd
    sd = dict(sd)
    for k, v in list(sd.items()):
        if k.startswith("vconv.0.") or k.startswith("vconv.1."):
            sd["ehead." + k[len("vconv.") :]] = v.clone()
        elif k.startswith("vfc.0."):
            sd["ehead.4." + k[len("vfc.0.") :]] = v.clone()
    sd["ehead.6.weight"] = sd["vfc.2.weight"][2:3].clone()
    sd["ehead.6.bias"] = sd["vfc.2.bias"][2:3].clone()
    return sd


def dense_x(idx, scal):
    b = idx.shape[0]
    ones = torch.ones(b, MAX_ACTIVE, device=scal.device, dtype=scal.dtype)
    x = torch.zeros(b, SPARSE_DIM + 1, device=scal.device, dtype=scal.dtype)
    x = x.scatter(1, idx.long(), ones)[:, :SPARSE_DIM]
    return torch.cat([x, scal], 1)


class Tier1Export(nn.Module):
    def __init__(self, trunk, t2=None, pos_value=True):
        super().__init__()
        self.trunk = trunk
        self.t2 = t2
        self.pos_value = pos_value

    def forward(self, ridx, rscal):
        x = dense_x(ridx, rscal)
        h, v1 = self.trunk(x)
        if self.t2 is not None:
            # One value function: the tier-2 head's node value at the lattice
            # root (the turn start, nothing committed) -- the tier-1 call's
            # features are the root node's.
            out = self.t2(h, x)
            # --lview: its position value output instead.
            v1 = out[3][:, 0] if self.t2.lview and self.pos_value else out[2]
        return torch.sigmoid(v1), h.half()


class Tier2Export(nn.Module):
    def __init__(self, t2):
        super().__init__()
        self.t2 = t2

    def forward(self, hs, hidx, nidx, nscal, kid):
        # hs: the call's distinct trunk images [U, C, 7, 7]; hidx [B] each
        # row's (one upload per turn start, not per row).
        # kid: flat [T] indices row * 49*37 + cell * 37 + slot (no padding).
        h = hs.index_select(0, hidx.long())
        logit, vlog, v2, extra = self.t2(h.float(), dense_x(nidx, nscal))
        k = kid.long()
        out = (logit.reshape(-1).gather(0, k), torch.sigmoid(vlog.reshape(-1).gather(0, k)), torch.sigmoid(v2))
        if self.t2.lview:
            out = out + (extra[:, 1],)
        return out


def export_onnx(trunk, t2, out, dev, value_prior_tau=0.0, t1_from_t2=False, t1_node=False, t1_trunk=False, lview_v2=False):
    """`tier1.onnx` (turn start -> value, fp16 trunk image), `tier2.onnx`
    (trunk image + node + children -> children's logits and values, node
    value) and `lattice.json` (the trunk's width)."""
    trunk.eval()
    t2.eval()
    b, k = 64, 24
    c = trunk.net.stem[0].out_channels
    pad = torch.full((b, MAX_ACTIVE), SPARSE_DIM, dtype=torch.int32, device=dev)
    sc = torch.zeros(b, N_SCALARS, device=dev)
    torch.onnx.export(
        Tier1Export(trunk, None if t1_trunk else t2 if t1_from_t2 or t2.lview else None, not t1_node).to(dev).eval(),
        (pad, sc),
        os.path.join(out, "tier1.onnx"),
        input_names=["ridx", "rscal"],
        output_names=["v1", "h"],
        dynamic_axes={"ridx": {0: "b"}, "rscal": {0: "b"}, "v1": {0: "b"}, "h": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        Tier2Export(t2).to(dev).eval(),
        (
            torch.zeros(8, c, N, N, dtype=torch.float16, device=dev),
            torch.zeros(b, dtype=torch.int32, device=dev),
            pad.clone(),
            sc.clone(),
            torch.zeros(b * k, dtype=torch.int32, device=dev),
        ),
        os.path.join(out, "tier2.onnx"),
        input_names=["hs", "hidx", "nidx", "nscal", "kid"],
        output_names=["logit", "value", "v2"] + (["energy"] if t2.lview else []),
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
    with open(os.path.join(out, "lattice.json"), "w") as f:
        meta = {"c_trunk": c, "trunk_gather": True}
        if t2.lview:
            meta["lview"] = True
        if lview_v2:
            meta["lview_v2"] = True
        if value_prior_tau > 0:
            # The search's priors: children's values over this temperature.
            meta["value_prior_tau"] = value_prior_tau
        json.dump(meta, f)


def group_log_softmax(logit, group, n_groups):
    """log-softmax of `logit` within each group id."""
    m = torch.full((n_groups,), -1e30, device=logit.device).scatter_reduce(0, group, logit, "amax")
    e = torch.exp(logit - m[group])
    s = torch.zeros(n_groups, device=logit.device).index_add_(0, group, e)
    return logit - m[group] - torch.log(s[group])


class HostCol:
    """A per-kid column kept in pinned host memory: indexing with a device index tensor gathers on the host and
    moves the rows to the device (a batch's ~13k kids), so large-tree data (40M+ kids) leaves the VRAM free."""

    def __init__(self, a, dev):
        self.a = torch.from_numpy(np.ascontiguousarray(a)).pin_memory() if torch.cuda.is_available() else torch.from_numpy(np.ascontiguousarray(a))
        self.dev = dev

    def __getitem__(self, idx):
        return self.a[idx.cpu()].to(self.dev, non_blocking=True)


KIDS_HOST_MIN = int(os.environ.get("KIDS_HOST_MIN", 20_000_000))  # more kids than this: kid columns on the host


class T2Set:
    """Records and kids on the device, with CSR offsets (kid columns on the host beyond KIDS_HOST_MIN kids)."""

    def __init__(self, recs, kids, dev, all_visit_targets=False, slots=SLOTS):
        t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a if dt is None else a.astype(dt))).to(dev)
        host = len(kids) > KIDS_HOST_MIN
        tk = (lambda a, dt=None: HostCol(a if dt is None else a.astype(dt), dev)) if host else t
        if host:
            print(f"T2Set: {len(kids)} kids > {KIDS_HOST_MIN}: kid columns in pinned host memory")
        self.ract = t(recs["ract"].view(np.int16))
        self.rn = t(recs["rn"])
        self.rscal = t(recs["rscal"], np.float32)
        self.nact = t(recs["nact"].view(np.int16))
        self.nn = t(recs["nn"])
        self.nscal = t(recs["nscal"], np.float32)
        self.q = t(recs["q"], np.float32)
        self.nkids = t(recs["kids"], np.int64)
        self.off = torch.cumsum(self.nkids, 0) - self.nkids
        # Per-kid indices as int32 (widened per batch): large-tree data has 40M+ kids (2026-10-26: int64 OOMed).
        self.kflat = tk(kids["cell"].astype(np.int32) * slots + kids["slot"].astype(np.int32))
        self.kcell = tk(kids["cell"], np.int32)
        self.kn = tk(kids["n"], np.float32)
        self.kq = tk(kids["q"], np.float32)
        # Value targets: sink-return means only (unless the older all-visit
        # values are asked for); records without one train the priors only.
        ok = (recs["sink"] == 1) | all_visit_targets
        self.qok = t(ok & (recs["q"] >= 0))
        kqok = np.repeat(ok, recs["kids"].astype(np.int64)) & (kids["q"] >= 0)
        self.kqok_frac = float(kqok.mean()) if len(kqok) else 0.0
        self.kqok = tk(kqok)
        self.stage = recs["stage"]
        self.n = len(recs)
        if slots == LV_SLOTS:
            # The old (37 shared slots) slot of each kid, for a teacher.
            off = np.array([LV_FATE_OFF, LV_MOVE_OFF, LV_SPAWN_OFF, LV_SPAWN_OFF])[np.repeat(recs["stage"], recs["kids"].astype(np.int64))]
            self.kslot_old = tk((kids["slot"].astype(np.int64) - off).astype(np.int32))

    def set_old(self, old, dev):
        t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a if dt is None else a.astype(dt))).to(dev)
        self.oract = t(old["ract"].view(np.int16))
        self.orn = t(old["rn"])
        self.orscal = t(old["rscal"], np.float32)
        self.onact = t(old["nact"].view(np.int16))
        self.onn = t(old["nn"])
        self.onscal = t(old["nscal"], np.float32)

    def batch(self, idx):
        cnt = self.nkids[idx]
        rec_of = torch.repeat_interleave(torch.arange(len(idx), device=idx.device), cnt)
        start = torch.repeat_interleave(self.off[idx], cnt)
        first = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        kid = start + torch.arange(len(rec_of), device=idx.device) - first
        return rec_of, kid


VALUE_LOSS = "mse"  # 2026-10-25: MSE vs BCE 0.484 +- 0.044 (128 games), switched as neutral
MSE_SCALE = 2.5


def vloss(logit, y):
    """A value loss on soft targets in [0, 1]: BCE, or with --value-loss mse
    MSE_SCALE * (sigmoid(logit) - y)^2. Both are minimized at p = E[y]; the
    scale makes MSE's logit gradient 2 k (p - y) p (1 - p) match BCE's (p - y)
    at p (1 - p) = 0.2, the targets' mean, so only the tails are reweighted."""
    if VALUE_LOSS == "mse":
        return MSE_SCALE * F.mse_loss(torch.sigmoid(logit), y)
    if VALUE_LOSS == "mse_raw":  # holdout readout only: unscaled MSE
        return F.mse_loss(torch.sigmoid(logit), y)
    if VALUE_LOSS == "bce_excess":  # holdout readout only: BCE minus the targets' entropy (its floor)
        yc = y.clamp(1e-6, 1 - 1e-6)
        return F.binary_cross_entropy_with_logits(logit, y) + (yc * yc.log() + (1 - yc) * (1 - yc).log()).mean()
    return F.binary_cross_entropy_with_logits(logit, y)


def masked_bce(logit, y, m):
    if not bool(m.any()):
        return logit.sum() * 0.0
    return vloss(logit[m], y[m])


def losses(trunk, t2, ds, idx, grad_trunk=False, counts=False, cdf2=None, aux=None, rank=None):
    with torch.set_grad_enabled(grad_trunk and torch.is_grad_enabled()):
        rx = dense(ds.ract[idx], ds.rn[idx], ds.rscal[idx])
        h, _ = trunk(rx)
    logit, vlog, v, _ = t2(h, dense(ds.nact[idx], ds.nn[idx], ds.nscal[idx]))
    rec_of, kid = ds.batch(idx)
    flat = ds.kflat[kid].long()
    lg = logit[rec_of, flat]
    vl = vlog[rec_of, flat]
    # Groups: (record in batch, cell).
    group = rec_of * CELLS + ds.kcell[kid].long()
    ng = len(idx) * CELLS
    lp = group_log_softmax(lg, group, ng)
    teach = getattr(ds, "teacher", None)
    if teach is not None and getattr(ds, "teacher_lview", False):
        # A lattice-view teacher (growing a net by function matching): its
        # outputs on the very same inputs are the targets.
        tt, tt2 = teach
        with torch.no_grad():
            th, _ = tt(rx)
            tlog, tvlog, tv, _ = tt2(th, dense(ds.nact[idx], ds.nn[idx], ds.nscal[idx]))
            tp = torch.exp(group_log_softmax(tlog[rec_of, flat], group, ng))
            tkv = torch.sigmoid(tvlog[rec_of, flat])
            tnv = torch.sigmoid(tv)
        n_cells = (torch.zeros(ng, device=lg.device).index_add_(0, group, torch.ones_like(tp)) > 0).sum().clamp(min=1)
        h_t = -(tp * torch.log(tp.clamp(min=1e-9))).sum() / n_cells
        l_prior = -(tp * lp).sum() / n_cells
        l_val = vloss(vl, tkv)
        l_node = vloss(v, tnv)
        if counts:
            return l_prior, l_val, l_node, h_t, len(kid), len(idx)
        return l_prior, l_val, l_node, h_t
    if teach is not None:
        # An old-view teacher's outputs on the same nodes are the targets:
        # per-cell prior softmax over the offered kids, kid and node values,
        # and its tier-1 value for the position value at the root.
        tt, tt2 = teach
        with torch.no_grad():
            th, _ = tt(dense(ds.oract[idx], ds.orn[idx], ds.orscal[idx]))
            tlog, tvlog, tv, _ = tt2(th, dense(ds.onact[idx], ds.onn[idx], ds.onscal[idx]))
            oflat = ds.kcell[kid].long() * SLOTS + ds.kslot_old[kid].long()
            tl = tlog[rec_of, oflat]
            tp = torch.exp(group_log_softmax(tl, group, ng))
            tkv = torch.sigmoid(tvlog[rec_of, oflat])
            tnv = torch.sigmoid(tv)
            troot = torch.sigmoid(tt2(th, dense(ds.oract[idx], ds.orn[idx], ds.orscal[idx]))[2])
        n_cells = (torch.zeros(ng, device=lg.device).index_add_(0, group, torch.ones_like(tl)) > 0).sum().clamp(min=1)
        h_t = -(tp * torch.log(tp.clamp(min=1e-9))).sum() / n_cells
        l_prior = -(tp * lp).sum() / n_cells
        l_val = vloss(vl, tkv)
        l_node = vloss(v, tnv)
        pv = t2(h, rx)[3][:, 0]
        l_root = vloss(pv, troot)
        ds.last_root = l_root
        if counts:
            return l_prior, l_val, l_node, h_t, len(kid), len(idx)
        return l_prior, l_val, l_node, h_t
    tot = torch.zeros(ng, device=lg.device).index_add_(0, group, ds.kn[kid])
    tgt = ds.kn[kid] / tot[group].clamp(min=1e-9)
    # Cells where fewer than min_support kids have visits carry no
    # comparison between choices (one-hot: the only one tried); skip them.
    supp = torch.zeros(ng, device=lg.device).index_add_(0, group, (ds.kn[kid] > 0).float())
    cell_ok = (tot > 0) & (supp >= getattr(ds, "min_support", 1))
    tgt = tgt * cell_ok[group]
    n_cells = cell_ok.sum().clamp(min=1)
    l_prior = -(tgt * lp).sum() / n_cells
    # Its floor: the targets' own entropy.
    h_tgt = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / n_cells
    km, qm = ds.kqok[kid], ds.qok[idx]
    l_val = masked_bce(vl, ds.kq[kid], km)
    l_node = masked_bce(v, ds.q[idx], qm)
    if cdf2 is not None and aux is not None:
        aux["cdf2"], aux["cdf2_cover"] = cdf2_terms(cdf2, t2, rec_of, flat, ds.kq[kid], km,
                                                    kth=ds.kth[kid] if getattr(ds, "kth", None) is not None else None)
    if rank is not None and aux is not None and getattr(ds, "ranks", None) is not None:
        rt = rank_terms(rank, t2, ds, idx)
        if rt is not None:
            aux["rank"], aux["rank_cover"] = rt
    if counts:
        return l_prior, l_val, l_node, h_tgt, int(km.sum()), int(qm.sum())
    return l_prior, l_val, l_node, h_tgt


def vloss_elem(logit, y):
    """Per-element version of `vloss`, for per-record blending with real game outcomes."""
    if VALUE_LOSS == "mse":
        return MSE_SCALE * (torch.sigmoid(logit) - y).pow(2)
    if VALUE_LOSS == "mse_raw":
        return (torch.sigmoid(logit) - y).pow(2)
    if VALUE_LOSS == "bce_excess":
        yc = y.clamp(1e-6, 1 - 1e-6)
        return F.binary_cross_entropy_with_logits(logit, y, reduction="none") + (
            yc * yc.log() + (1 - yc) * (1 - yc).log()
        )
    return F.binary_cross_entropy_with_logits(logit, y, reduction="none")


def t1_loss(net, xs, ys, idx, out=None, has_out=None, outcome_weight=0.0):
    logit = net(xs.dense(idx))
    if outcome_weight <= 0.0 or out is None or has_out is None:
        return vloss(logit, ys[idx])
    m = has_out[idx]
    if not bool(m.any()):
        return vloss(logit, ys[idx])
    ls = vloss_elem(logit, ys[idx])
    lo = vloss_elem(logit, out[idx])
    return torch.where(m, (1.0 - outcome_weight) * ls + outcome_weight * lo, ls).mean()


class RootValue(nn.Module):
    """Tier 1 as the tier-2 head's node value at the lattice root: trunk
    image, then the head on the same (turn-start) features. With --lview
    its position-value output instead, unless `node`."""

    def __init__(self, trunk, t2, node=False):
        super().__init__()
        self.trunk = trunk
        self.t2 = t2
        self.node = node

    def forward(self, x):
        h, _ = self.trunk(x)
        out = self.t2(h, x)
        return out[3][:, 0] if self.t2.lview and not self.node else out[2]


CDF_BINS = 64


class CdfHead(nn.Module):
    """--cdf: the distribution of a turn start's tier-1 target. kind "bins":
    output k is a logit for target > (k + 0.5) / 64, each trained by BCE on
    that 0/1 event. kind "sh4" (the default since 2026-10-25): 4 scalars of
    a sinh-arcsinh distribution on the logit scale (sh4_g), trained by the
    same 64-event BCE; it kept ~99% of the 64-output head's gain over one
    shared CDF (cdfparam/fit.py, early-stopped). It reads the trunk image
    detached, so it learns beside the nets without changing them (nor the
    exported ONNX)."""

    def __init__(self, c, kind="bins"):
        super().__init__()
        self.kind = kind
        self.conv = nn.Conv2d(c, 8, 1)
        self.fc1 = nn.Linear(8 * CELLS, 128)
        self.fc2 = nn.Linear(128, CDF_BINS if kind == "bins" else 4)
        if kind == "sh4":
            nn.init.zeros_(self.fc2.weight)

    def forward(self, h):
        y = F.relu(self.conv(h.detach())).flatten(1)
        return self.fc2(F.relu(self.fc1(y)))


def sh4_g(o, lt):
    """The standard-normal argument of a sinh-arcsinh distribution on the
    logit scale at logit thresholds lt: o[..., :4] = location, log scale,
    skew, log tail weight; P(value <= t) = Phi(sh4_g(o, logit t))."""
    mu, s = o[..., 0:1], torch.exp(o[..., 1:2].clamp(-4, 3))
    eps, d = o[..., 2:3].clamp(-5, 5), torch.exp(o[..., 3:4].clamp(-2, 2))
    return torch.sinh((d * torch.asinh((lt - mu) / s) - eps).clamp(-8, 8))


def sh4_bce(o, y):
    """Mean BCE of a sh4 distribution ([N, 4]) on the 64 events y > (k + 0.5) / 64."""
    t = (torch.arange(CDF_BINS, device=y.device) + 0.5) / CDF_BINS
    g = sh4_g(o, (torch.log(t) - torch.log1p(-t))[None, :])
    e = (y[:, None] > t[None, :]).float()
    return -(e * torch.special.log_ndtr(-g) + (1 - e) * torch.special.log_ndtr(g)).mean()


def sh4_pit(o, y):
    """P(value <= y) under each sh4 distribution (uniform when calibrated)."""
    yc = y.clamp(1e-4, 1 - 1e-4)
    return torch.special.ndtr(sh4_g(o, (torch.log(yc) - torch.log1p(-yc))[:, None])[:, 0])


class Cdf2Head(nn.Module):
    """--cdf2: per tier-2 child (cell, slot), the distribution of its value
    target from the tier-2 block features (detached, so the nets are
    unchanged). kind "ln": logit-normal (mean, log-sd), trained by NLL;
    kind "sh4" (the default since 2026-10-25): sinh-arcsinh on the logit
    scale, trained by the 64-event BCE as the tier-1 head."""

    def __init__(self, ch, slots, kind="ln"):
        super().__init__()
        self.slots = slots
        self.kind = kind
        k = 2 if kind == "ln" else 4
        self.out = nn.Conv2d(ch, k * slots, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if kind == "kth":
            # (a, b, c, d): location a + b log k, log-scale c + d log k, logit scale.
            with torch.no_grad():
                self.out.bias[:slots] = -0.4
                self.out.bias[2 * slots : 3 * slots] = -0.9
        if kind == "sh4":
            with torch.no_grad():
                self.out.bias[:slots] = -0.37  # logit of the kid targets' mean (~0.41)
                self.out.bias[slots : 2 * slots] = 0.2

    def forward(self, y):
        o = self.out(y.detach())
        b, S = o.shape[0], self.slots
        flat = lambda t: t.reshape(b, S, CELLS).transpose(1, 2).reshape(b, CELLS * S)
        if self.kind in ("sh4", "kth"):
            return torch.stack([flat(o[:, i * S : (i + 1) * S]) for i in range(4)], -1)
        return flat(o[:, :S]), flat(o[:, S:]).clamp(-6, 3)


class RankHead(nn.Module):
    """--rank-head (2026-10-27, user): per tier-2 node, the distribution of the k-th best searched value among the
    turns found below it (k = 1..RANKS; lattice-gen --rank-visits: a rooted search's turns re-searched by tier 1 and
    sorted), each a sinh-arcsinh distribution (sh4) trained by the 64-event BCE. Reads the tier-2 block features
    detached (the nets are unchanged). Locations decrease with k: rank 1's, minus a cumulative softplus."""

    def __init__(self, ch, ranks=RANKS):
        super().__init__()
        self.ranks = ranks
        self.conv = nn.Conv2d(ch, 8, 1)
        self.fc1 = nn.Linear(8 * CELLS, 256)
        self.fc2 = nn.Linear(256, 4 * ranks)
        nn.init.zeros_(self.fc2.weight)
        with torch.no_grad():
            b = self.fc2.bias.view(ranks, 4)
            b.zero_()
            b[0, 0] = 0.0  # rank 1 near even
            b[1:, 0] = -4.0  # softplus(-4) ~ 0.018 logits per rank
            b[:, 1] = 0.0

    def forward(self, y):
        o = self.fc2(F.relu(self.fc1(F.relu(self.conv(y.detach())).flatten(1)))).view(-1, self.ranks, 4)
        mu = torch.cat([o[:, :1, 0], o[:, :1, 0] - torch.cumsum(F.softplus(o[:, 1:, 0]), 1)], 1)
        return torch.cat([mu[..., None], o[..., 1:]], -1)


def rank_terms(rank, t2, ds, idx):
    """--rank-head: the 64-event BCE over the (record, rank) pairs of the batch with targets, and the share inside
    the central 68.3% (0.683 when calibrated); None if the batch has none."""
    y = ds.ranks[idx].float()
    m = ~torch.isnan(y)
    if not bool(m.any()):
        return None
    o = rank(t2.last_y)[m]
    pit = sh4_pit(o, y[m])
    return sh4_bce(o, y[m]), ((pit > 0.15866) & (pit < 0.84134)).float().mean()


def kid_rank_loss(trunk, t2, ds, idx, tau, grad_trunk=True):
    """Kid-floor records (lattice-gen --kid-floor, t2k/): kids compared at
    an equal visit budget. Listwise: within each (record, cell) with at least
    two targeted kids, cross-entropy from softmax(target / tau) to
    softmax(kid value / tau) -- the search's priors from kid values
    (value_prior_tau) are exactly that softmax. Also returns the absolute
    kid-value BCE and the node-value BCE on these records."""
    with torch.set_grad_enabled(grad_trunk and torch.is_grad_enabled()):
        h, _ = trunk(dense(ds.ract[idx], ds.rn[idx], ds.rscal[idx]))
    _, vlog, v, _ = t2(h, dense(ds.nact[idx], ds.nn[idx], ds.nscal[idx]))
    rec_of, kid = ds.batch(idx)
    vl = vlog[rec_of, ds.kflat[kid].long()]
    km = ds.kqok[kid]
    l_abs = masked_bce(vl, ds.kq[kid], km)
    l_node = masked_bce(v, ds.q[idx], ds.qok[idx])
    group = (rec_of * CELLS + ds.kcell[kid].long())[km]
    ng = len(idx) * CELLS
    cnt = torch.zeros(ng, device=vl.device).index_add_(0, group, torch.ones_like(group, dtype=torch.float32))
    ok = cnt[group] >= 2
    if not bool(ok.any()):
        return vl.sum() * 0.0, l_abs, l_node
    g = group[ok]
    pt = torch.exp(group_log_softmax(ds.kq[kid][km][ok] / tau, g, ng))
    lp = group_log_softmax(torch.sigmoid(vl[km][ok]) / tau, g, ng)
    l_rank = -(pt * lp).sum() / (cnt >= 2).sum().clamp(min=1)
    return l_rank, l_abs, l_node


def cdf2_terms(cdf2, t2, rec_of, flat, kq, km, kth=None):
    """The children's value-target loss (ln: mean NLL on the logit scale;
    sh4: the 64-event BCE) and the share inside the central 68.3% (0.683
    when calibrated). kth (2026-10-28, user): per kid and birth k, the KL from
    the k-th turn's tier-1 CDF (logit-normal: location, scale) to the head's
    logit-normal for birth k (location a + b log k, log-scale c + d log k);
    the share of targets whose location is within one predicted sd."""
    if cdf2.kind == "kth":
        o = cdf2(t2.last_y)[rec_of, flat]
        t = kth.float()
        mt, st = t[..., 0], t[..., 1]
        ok = ~torch.isnan(mt) & ~torch.isnan(st)
        if not bool(ok.any()):
            z0 = o.sum() * 0.0
            return z0, z0
        lk = torch.log(torch.arange(1, t.shape[1] + 1, device=o.device, dtype=o.dtype))[None, :]
        mp = o[:, :1] + o[:, 1:2] * lk
        sp = torch.exp((o[:, 2:3] + o[:, 3:4] * lk).clamp(-4, 2))
        mt, st, mp, sp = mt[ok], st[ok].clamp(min=0.02), mp[ok], sp[ok]
        kl = torch.log(sp / st) + (st * st + (mt - mp) ** 2) / (2 * sp * sp) - 0.5
        return kl.mean(), ((mt - mp).abs() < sp).float().mean()
    if cdf2.kind == "sh4":
        o = cdf2(t2.last_y)[rec_of, flat][km]
        if len(o) == 0:
            z0 = o.sum() * 0.0
            return z0, z0
        pit = sh4_pit(o, kq[km])
        return sh4_bce(o, kq[km]), ((pit > 0.15866) & (pit < 0.84134)).float().mean()
    mu, ls = cdf2(t2.last_y)
    mu, ls = mu[rec_of, flat][km], ls[rec_of, flat][km]
    if len(mu) == 0:
        z0 = mu.sum() * 0.0
        return z0, z0
    q = kq[km].clamp(1e-3, 1 - 1e-3)
    z = torch.log(q) - torch.log1p(-q)
    r = (z - mu) * torch.exp(-ls)
    return (0.5 * r * r + ls).mean() + 0.9189385, (r.abs() < 1).float().mean()


def cdf_loss(trunk, head, xs, ys, idx):
    # The trunk in eval mode, as the head is read: train-mode (batch
    # statistic) features left it miscalibrated at inference (2026-10-22:
    # mean P(target > t) 0.290 vs 0.324 observed, BCE 0.164 vs 0.153).
    modes = [m.training for m in trunk.modules()]
    trunk.eval()
    with torch.no_grad():
        h, _ = trunk(xs.dense(idx))
    for m, t in zip(trunk.modules(), modes):
        m.training = t
    if head.kind == "sh4":
        return sh4_bce(head(h), ys[idx])
    t = (torch.arange(CDF_BINS, device=ys.device) + 0.5) / CDF_BINS
    return F.binary_cross_entropy_with_logits(head(h), (ys[idx][:, None] > t[None, :]).float())


def load_energy(dirs):
    rs = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "t1e", "chunk_*.bin"))):
            with open(p, "rb") as f:
                rec = int(np.frombuffer(f.read(16)[12:16], "<u4")[0])
            if rec == E_DTYPE.itemsize:
                rs.append(read_chunk(p, b"MLTE", E_DTYPE))
                continue
            old = read_chunk(p, b"MLTE", E_DTYPE_V1)
            r = np.zeros(len(old), E_DTYPE)
            for k in E_DTYPE_V1.names:
                r[k] = old[k]
            r["q"] = r["sv"] = r["prior"] = np.nan
            rs.append(r)
    return np.concatenate(rs) if rs else np.zeros(0, E_DTYPE)


def root_groups(recs, min_visits):
    """Only the energy groups whose children's visits total at least
    `min_visits` (searched roots; interior turns under ~256 visits have one
    visit per child under progressive widening: uniform targets)."""
    if min_visits <= 0 or len(recs) == 0:
        return recs
    kind = recs["kind"]
    gid = np.cumsum(kind == 0) - 1
    ok = gid >= 0
    tot = np.bincount(gid[ok & (kind == 1)], weights=recs["visits"][ok & (kind == 1)].astype(np.float64), minlength=gid.max() + 1)
    return recs[ok & (tot[np.maximum(gid, 0)] >= min_visits)]


class ESet:
    """Energy groups: a turn start, then its tier-1 children (complete
    declarations) with their visits. Sparse rows on the device."""

    def __init__(self, recs, dev):
        kind = recs["kind"]
        start = np.flatnonzero(kind == 0)
        gid = np.cumsum(kind == 0) - 1
        child = np.flatnonzero((kind == 1) & (gid >= 0))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
        # The sparse rows (~3 GB at 11M rows) stay in host memory and only a
        # batch's rows go to the device: on it they filled the 8 GB card with
        # the activations, and a full card preceded two host crashes
        # (2026-10-12, 2026-10-13).
        host = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        self.dev = dev
        self.act = host(recs["active"].view(np.int16))
        self.cnt = host(recs["n_active"])
        self.scal = host(recs["scalars"].astype(np.float32))
        self.visits = t(recs["visits"].astype(np.float32))
        self.q = t(recs["q"].astype(np.float32))
        self.prior = t(recs["prior"].astype(np.float32))
        # Static values -- or, from LATGEN_ENERGY_SMOOTH data, visits beyond the first pooled over near-duplicates.
        self.sv = t(recs["sv"].astype(np.float32))
        self.root = t(start.astype(np.int64))
        # Children in CSR order per group.
        self.child = t(child.astype(np.int64))
        self.cgroup = t(gid[child].astype(np.int64))
        n = np.bincount(gid[child], minlength=len(start))
        self.n = len(start)
        self.nkids = t(n.astype(np.int64))
        self.off = torch.cumsum(self.nkids, 0) - self.nkids

    def x(self, rows):
        r = rows.cpu()
        return dense(self.act[r].to(self.dev), self.cnt[r].to(self.dev), self.scal[r].to(self.dev))


ENERGY_TARGET = {"kind": "visits", "tau": 0.02, "cq_visit": 50.0, "cq_scale": 0.1}


def energy_targets(es, rows, grp, n_groups):
    """Per child its target share in its group. `visits`: visit shares.
    `value`: softmax of searched values / tau. `cq` (Gumbel MuZero's
    completed-Q policy): softmax(log prior + (cq_visit + max visits) *
    cq_scale * q), q min-max normalized per group. Groups from records
    without values (version 1) fall back to visit shares."""
    dev = rows.device
    n = es.visits[rows]
    tot = torch.zeros(n_groups, device=dev).index_add_(0, grp, n)
    vis = n / tot[grp].clamp(min=1e-9)
    kind = ENERGY_TARGET["kind"]
    if kind == "visits":
        return vis
    if kind == "smooth":
        # LATGEN_ENERGY_SMOOTH data (2026-11-14): visits beyond the first pooled over near-duplicate turns.
        m = torch.nan_to_num(es.sv[rows], nan=0.0).clamp(min=0.0)
        mt = torch.zeros(n_groups, device=dev).index_add_(0, grp, m)
        return torch.where(mt[grp] > 0, m / mt[grp].clamp(min=1e-9), vis)
    if kind == "visits1":
        # Without each child's first visit (its value evaluation when widening found it; user 2026-11-14, as
        # KataGo's policy target pruning): ~half of a root's visit target was that floor over ~450 sampled turns.
        # Groups where no child got a second visit fall back to visit shares.
        m = (n - 1.0).clamp(min=0.0)
        mt = torch.zeros(n_groups, device=dev).index_add_(0, grp, m)
        return torch.where(mt[grp] > 0, m / mt[grp].clamp(min=1e-9), vis)
    q = es.q[rows]
    bad = torch.zeros(n_groups, device=dev).index_add_(0, grp, torch.isnan(q).float()) > 0
    q = torch.nan_to_num(q, nan=0.0)
    if kind == "value":
        score = q / ENERGY_TARGET["tau"]
    else:
        big = torch.full((n_groups,), -1e30, device=dev)
        qmax = big.scatter_reduce(0, grp, q, "amax")
        qmin = -big.scatter_reduce(0, grp, -q, "amax")
        qn = (q - qmin[grp]) / (qmax - qmin).clamp(min=1e-6)[grp]
        nmax = big.scatter_reduce(0, grp, n, "amax")
        sigma = (ENERGY_TARGET["cq_visit"] + nmax[grp]) * ENERGY_TARGET["cq_scale"]
        lp = torch.log(torch.nan_to_num(es.prior[rows], nan=1.0).clamp(min=1e-9))
        score = lp + sigma * qn
    t = torch.exp(group_log_softmax(score, grp, n_groups))
    return torch.where(bad[grp], vis, t)


def energy_chunks(cnt, max_kids):
    """Contiguous ranges of groups holding at most `max_kids` children each
    (a bigger group alone)."""
    out, start, tot = [], 0, 0
    for i, k in enumerate(cnt.tolist()):
        if i > start and tot + k > max_kids:
            out.append((start, i))
            start, tot = i, 0
        tot += k
    out.append((start, len(cnt)))
    return out


@torch.no_grad()
def energy_sharpness(trunk, t2, es, g, max_kids=None):
    """Target-independent energy read-outs over groups `g` (user 2026-11-14, policy sharpness): the softmax's mass
    on the most-visited child and on the 10 most visited, how often the top energy is the most-visited child, its
    mass on children with one visit, and the energies' sd within a group. Sums over the groups (divide by len(g))."""
    h, _ = trunk(es.x(es.root[g]))
    cnt = es.nkids[g]
    out = torch.zeros(7, device=g.device)
    ranges = energy_chunks(cnt, max_kids) if max_kids else [(0, len(g))]
    for a, b in ranges:
        gc, cc = g[a:b], cnt[a:b]
        grp = torch.repeat_interleave(torch.arange(b - a, device=g.device), cc)
        first = torch.repeat_interleave(torch.cumsum(cc, 0) - cc, cc)
        rows = es.child[torch.repeat_interleave(es.off[gc], cc) + torch.arange(len(grp), device=g.device) - first]
        e = t2(h[a:b][grp], es.x(rows))[3][:, 1]
        p = torch.exp(group_log_softmax(e, grp, b - a))
        n = es.visits[rows]
        for k in range(b - a):
            s = grp == k
            if not s.any():
                continue
            nk, pk, ek = n[s], p[s], e[s]
            order = torch.argsort(nk, descending=True)
            out[0] += pk[order[0]]
            out[1] += pk[order[:10]].sum()
            out[2] += float(torch.argmax(ek) == order[0] or nk[torch.argmax(ek)] == nk[order[0]])
            out[3] += pk[nk <= 1].sum()
            out[4] += ek.std() if len(ek) > 1 else 0.0
            # Plan-family read-outs (meaningful on LATGEN_ENERGY_SMOOTH data, where sv is pooled visits): mass on
            # children at least half as visited as the top family, and whether the top energy is one of them.
            sk = torch.nan_to_num(es.sv[rows][s], nan=0.0)
            fam = sk >= 0.5 * sk.max()
            out[5] += pk[fam].sum()
            out[6] += float(fam[torch.argmax(ek)])
    return out


def energy_loss(trunk, t2, es, g, grad_trunk=True, max_kids=None, backward_scale=None):
    """Cross-entropy of the softmax over each group's children's energies
    against their targets (`energy_targets`); and its floor (the targets'
    entropy).

    `max_kids`: tier 2 runs over chunks of whole groups of at most that many
    children. The softmax is per group, so the loss is unchanged; in training
    mode only BatchNorm's batch statistics differ. `backward_scale`: each
    chunk's share of backward_scale * ce is back-propagated as soon as it is
    computed, so only one chunk's activations are held, and the returned ce is
    detached. c16 widening raised children per group from 18 to 85 (64
    groups: 5.5k children a step, ~6.5 GB; 2026-10-14)."""
    with torch.set_grad_enabled(grad_trunk and torch.is_grad_enabled()):
        h, _ = trunk(es.x(es.root[g]))
    cnt = es.nkids[g]
    ng = max(len(g), 1)
    ranges = energy_chunks(cnt, max_kids) if max_kids else [(0, len(g))]
    ce = hf = 0
    for i, (a, b) in enumerate(ranges):
        gc, cc = g[a:b], cnt[a:b]
        grp = torch.repeat_interleave(torch.arange(b - a, device=g.device), cc)
        first = torch.repeat_interleave(torch.cumsum(cc, 0) - cc, cc)
        rows = es.child[torch.repeat_interleave(es.off[gc], cc) + torch.arange(len(grp), device=g.device) - first]
        e = t2(h[a:b][grp], es.x(rows))[3][:, 1]
        lp = group_log_softmax(e, grp, b - a)
        tgt = energy_targets(es, rows, grp, b - a)
        c_ce = -(tgt * lp).sum() / ng
        c_hf = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / ng
        if backward_scale is not None and c_ce.requires_grad:
            (backward_scale * c_ce).backward(retain_graph=i < len(ranges) - 1)
            c_ce = c_ce.detach()
        ce, hf = ce + c_ce, hf + c_hf
    return ce, hf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", help="lattice-gen output dirs (their t1/ and t2/)")
    ap.add_argument("--t2-sub", default="t2", help="tier-2 records subdir(s), comma-separated: t2, t2m (rooted records with mean targets, lattice-gen --rooted-mean-too), t2b (back-filled from tier 1, lattice-gen --t2-backfill)")
    ap.add_argument("--t1", help="tier-1 steps net.pt to start from (default: random init)")
    ap.add_argument("--t1-arch", default="res:32x4")
    ap.add_argument("--arch", default="32x2", help="tier-2 CHANNELSxBLOCKS")
    ap.add_argument("--init", help="tier-2 weights to start from (t2.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0, help="passes over the tier-2 records")
    ap.add_argument("--steps-from", choices=("all", "other"), default="all", help="with --t2h-share: 'other' counts --epochs as passes over the non-harvested records at their (1 - share) of each batch, so adding harvested data keeps the steps over the rest unchanged")
    ap.add_argument("--batch", type=int, default=512, help="tier-2 records per step")
    ap.add_argument("--t1-batch", type=int, default=256, help="tier-1 records per step")
    ap.add_argument("--t1-weight", type=float, default=1.0)
    ap.add_argument("--freeze-bn", action="store_true", help="keep BatchNorm statistics fixed (layers in eval mode) while training the weights")
    ap.add_argument("--norm", choices=["bn", "fixup", "fixscale", "onenorm"], default=None,
                    help="normalization (KataGo's kinds; see minions_steps_learner.NORM); default: the --t1/--init checkpoint's, else bn")
    ap.add_argument("--gpool", action="store_true", help="global pooling bias in every residual block (trunk and tier 2; zero-initialized, so older checkpoints load as they were); on automatically for checkpoints that have it")
    ap.add_argument("--bn-recal-sub", default="", help="the BatchNorm re-estimate's tier-2 batches from these record dirs (e.g. t2b: lattice nodes self-play search expanded) instead of the training records")
    ap.add_argument("--bn-recal", type=int, default=200, help="re-estimate BatchNorm statistics exactly over this many batches after training (0 = keep the moving estimate)")
    ap.add_argument("--prior-weight", type=float, default=1.0)
    ap.add_argument("--t1-from-t2", action="store_true", help="no separate tier-1 value: tier 1 is the tier-2 head's node value at the lattice root (turn records train it there)")
    ap.add_argument("--value-prior-tau", type=float, default=0.0, help="export with value-based search priors at this temperature (lattice.json); the prior head is then unused")
    ap.add_argument("--lview", action="store_true", help="lattice-view records (lview.rs): per-kind output slots, a position-value output (tier 1 reads it) and an energy output trained on t1e/ groups")
    ap.add_argument("--lview-v2", action="store_true", help="lattice-view v2 encoding (plane 24 spawn-skip, stage/net-worth/necro-escape/gy scalars); auto-preserved whenever input checkpoint meta.json/lattice.json has lview_v2: true")
    ap.add_argument("--outcome-weight", type=float, default=0.0, help="blend weight in [0, 1] on real game outcome loss for t1 records stamped with stepsp::outcome_code at offset 14 (bits 0-1: 1=loss 0.0, 2=draw 0.5, 3=win 1.0; 0=unknown/legacy uses search target only)")
    ap.add_argument("--t1-trunk", action="store_true", help="tier 1 is the trunk's own value head, trained on the tier-1 targets alone (not the tier-2 node value, whose rooted records carry best-completion targets); overrides --t1-node / --lview's position value for export")
    ap.add_argument("--t1-node", action="store_true", help="--lview: export tier 1 as the node value at the root (as --t1-from-t2) instead of the position-value output")
    ap.add_argument("--teacher", help="an old-view lattice net dir (net.pt, t2.pt, meta.json): tier-2 targets are its outputs on the same nodes (records need --teacher-view .old files); the position value learns its tier-1 value")
    ap.add_argument("--energy-weight", type=float, default=1.0)
    ap.add_argument("--energy-target", choices=["visits", "visits1", "smooth", "value", "cq"], default="visits", help="energy targets over a turn start's tier-1 children: visit shares (visits1: without each child's first visit), softmax(value / --energy-tau), or completed-Q (Gumbel)")
    ap.add_argument("--energy-tau", type=float, default=0.02)
    ap.add_argument("--energy-batch", type=int, default=64, help="energy groups per step")
    ap.add_argument("--energy-chunk-kids", type=int, default=2048, help="tier 2 runs the energy batch in chunks of whole groups with at most this many children, back-propagating each (same loss; bounds VRAM; 0 = one pass)")
    ap.add_argument("--energy-min-group-visits", type=int, default=0, help="train and report energy only on groups whose children's visits total at least this (e.g. 800: searched roots only)")
    ap.add_argument("--energy-only", action="store_true", help="train the energy head (T2Net.ehead) alone, on the energy loss, with everything else frozen and BatchNorm statistics fixed (the other outputs stay exactly as they were); steps = --epochs passes over the energy groups")
    ap.add_argument("--energy-recal-kids", type=int, default=0, help="the same for the BatchNorm re-estimate (no gradients; 0 = one pass)")
    ap.add_argument("--energy-recal-batch", type=int, default=0,
                    help="energy groups per BatchNorm re-estimate pass (0 = --energy-batch); large-tree groups (~700 children) need fewer")
    ap.add_argument("--t1-min-visits", type=int, default=0, help="train tier 1 only on value targets searched at least this deep (the holdout keeps them all)")
    ap.add_argument("--t1-root-visits", type=int, default=600, help="holdout also reports tier 1 on targets at least this deep (searched roots)")
    ap.add_argument("--min-cell-support", type=int, default=1, help="prior targets only for cells where at least this many kids have visits")
    ap.add_argument("--value-weight", type=float, default=1.0, help="tier-2 child and node values")
    ap.add_argument("--value-loss", choices=("bce", "mse"), default="mse", help="loss on every soft value target (tier-2 kid and node values, tier 1, teachers); mse is scaled by --mse-scale (see vloss); the CDF head stays BCE")
    ap.add_argument("--mse-scale", type=float, default=2.5)
    ap.add_argument("--freeze-trunk", action="store_true", help="train tier 2 only, on a fixed tier 1")
    ap.add_argument("--t2-detach", action="store_true", help="tier-2 losses do not train the shared trunk (tier 1 learns from its own targets only)")
    ap.add_argument("--all-visit-targets", action="store_true", help="also train values on older records, whose values averaged every visit")
    ap.add_argument("--anchor", type=float, default=0.0, help="blend the trained weights toward the starting ones: w = a * w0 + (1 - a) * w")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--holdout-every", type=int, default=20)
    ap.add_argument("--export-only", action="store_true", help="export --t1/--init (or random weights) to --out")
    ap.add_argument("--t2h-share", type=float, default=0.0, help="each tier-2 batch takes this fraction from harvested (t2h/) records and the rest from the others (0: uniform over all records)")
    ap.add_argument("--t2h-prior-q", type=float, default=0.0, help="harvested prior targets = softmax(kid q / TAU) over kids with value targets (0 = their visits)")
    ap.add_argument("--t2h-prior-temp", type=float, default=1.0, help="harvested prior targets = visits^(1/T)")
    ap.add_argument("--min-prior-share", type=float, default=0.05, help="refuse to train when fewer tier-2 records than this have prior targets (kid visits)")
    ap.add_argument("--t2h-drop-kids", action="store_true", help="ignore harvested (t2h/) kid targets (lattice-gen --harvest-kid-turns): node values only")
    ap.add_argument("--t2h-min-turns", type=int, default=0, help="harvested (t2h/) records only with at least this many turns behind their value (lattice-gen kid pad high byte)")
    ap.add_argument("--kid-rank-sub", default="", help="tier-2 records subdir (e.g. t2k, lattice-gen --kid-floor) whose kid targets train the kid values listwise (kid_rank_loss); its node values train too")
    ap.add_argument("--kid-rank-tau", type=float, default=0.1, help="kid_rank_loss temperature (as the search's value_prior_tau)")
    ap.add_argument("--kid-rank-weight", type=float, default=1.0)
    ap.add_argument("--kid-abs-weight", type=float, default=0.1, help="absolute BCE on the --kid-rank-sub kid targets (their level is noise-biased, their ranking is not)")
    ap.add_argument("--kid-rank-batch", type=int, default=256)
    ap.add_argument("--dump-preds", default="", help="diagnostic: save the starting net's node values and kid values on every tier-2 record (with their targets) to this .npz and exit")
    ap.add_argument("--average", nargs="+", default=None, help="net dirs: no training; --out gets the mean of their weights (net.pt, t2.pt), BatchNorm re-estimated on --data (--bn-recal) and the holdout reported")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cdf", action="store_true", help="also train a 64-output head on the trunk image (detached) for P(tier-1 target > (k + 0.5) / 64), saved as cdf.pt and continued from the --init net's directory")
    ap.add_argument("--cdf2", action="store_true", help="also train a per-child logit-normal head on the tier-2 block features (detached) for the children's value targets, saved as cdf2.pt (continued from beside --init)")
    ap.add_argument("--cdf-kind", choices=("bins", "sh4"), default="sh4", help="the --cdf head: 64 thresholds (cdf.pt) or 4 sinh-arcsinh scalars (cdf_sh4.pt)")
    ap.add_argument("--rank-head", action="store_true", help="also train the rank head (RankHead: the k-th best searched value below a node, k = 1..512, sh4) on records with .rank targets (t2r/), saved as rank.pt (continued from beside --init)")
    ap.add_argument("--cdf2-kind", choices=("ln", "sh4", "kth"), default="sh4", help="the --cdf2 head: logit-normal (cdf2.pt) or sinh-arcsinh (cdf2_sh4.pt)")
    ap.add_argument("--ckpt-every", type=int, default=250,
                    help="every this many steps, save the training state to --out/ckpt.pt; a rerun with the same --out and the same run "
                         "(data, archs, steps, seed) resumes from it; removed when training ends (0 = off)")
    ap.add_argument("--cdf-eval-every", type=int, default=20, help="early stopping for the --cdf/--cdf2 heads: every this many steps, their loss on held-out records; each keeps its best state of the run (the start included); 0 = off")
    ap.add_argument("--cdf-init", default="", help="cdf.pt to start the --cdf head from (default: beside --init)")
    ap.add_argument("--cdf-weight", type=float, default=1.0, help="the --cdf head's loss weight (it only trains the head)")
    ap.add_argument("--kth-dump", default="", help="with --cdf2-kind kth: after training, save the held-out kids' head outputs (a, b, c, d) and their .kth targets to this .npz")
    ap.add_argument("--cdf-lr", type=float, default=1e-3, help="the --cdf head's peak learning rate")
    ap.add_argument("--vram-frac", type=float, default=0.7, help="cap on this process's share of GPU memory (1 = none); a full 8 GB card preceded two host crashes. 0.75 let the caching allocator hold ~4.4 GB beside 3 matches (7.9 GB total, 2026-10-14). Peak allocated grows with children per energy group: 2.8 GB at 18/group (c4 widening), 3.77 GB at 36/group (c16; 0.45 OOMed), 4.46 GB at 49/group (gen 960, with expandable segments; it OOMed at 0.6 without them). Self-play waits for training and no new match chunk starts during it, so the card holds the learner plus at most one running match")
    args = ap.parse_args()
    if not (0.0 <= args.outcome_weight <= 1.0):
        sys.exit(f"--outcome-weight must be in [0, 1], got {args.outcome_weight}")
    if args.energy_target == "value" and args.energy_tau <= 0.0:
        sys.exit(f"--energy-tau must be > 0 with --energy-target value, got {args.energy_tau}")
    globals().update(VALUE_LOSS=args.value_loss, MSE_SCALE=args.mse_scale)
    torch.manual_seed(args.seed)
    ENERGY_TARGET.update(kind=args.energy_target, tau=args.energy_tau)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def mem(stage):
        """LEARNER_MEM set: peak GPU memory since the previous stage."""
        if dev == "cuda" and os.environ.get("LEARNER_MEM"):
            g = 2**30
            print(f"mem {stage}: peak allocated {torch.cuda.max_memory_allocated() / g:.2f} GB, reserved {torch.cuda.max_memory_reserved() / g:.2f} GB", flush=True)
            torch.cuda.reset_peak_memory_stats()

    if dev == "cuda" and args.vram_frac < 1:
        # A hard cap: past it the allocator frees its cache, then fails
        # (out of memory) rather than filling the card.
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    os.makedirs(args.out, exist_ok=True)
    import minions_steps_learner as _sl
    _sl.GPOOL = args.gpool or has_gpool(args.t1) or has_gpool(args.init)
    _sl.NORM = args.norm or norm_of(args.t1 or args.init)
    lview_v2 = bool(
        args.lview_v2
        or lview_v2_of(args.t1)
        or lview_v2_of(args.init)
        or (args.average and any(lview_v2_of(os.path.join(d, "net.pt")) for d in args.average))
    )
    if _sl.NORM != "bn":
        print(f"normalization: {_sl.NORM} (no batch statistics{'' if _sl.NORM != 'onenorm' else ' but the trunk ends'})")
    if _sl.GPOOL:
        print("global pooling bias in every residual block")
    if lview_v2:
        print("lview_v2 enabled (meta.json and lattice.json will carry lview_v2: true)")
    net1 = build_t1(args.t1_arch).to(dev)
    if args.t1:
        sd = torch.load(args.t1, map_location=dev)
        if isinstance(net1, PosNet):
            sd = pos_from_res(sd)
        load_lenient(net1, sd, "tier 1")
    trunk = Trunk(net1).to(dev)
    c_trunk = net1.stem[0].out_channels
    ch, blocks, heads = parse_arch(args.arch)
    t2 = T2Net(c_trunk, ch, blocks, args.lview, heads).to(dev)
    if args.init:
        load_lenient(t2, translate_t2(torch.load(args.init, map_location=dev), args.lview), "tier 2")
    if lview_v2:
        if args.t1 and not lview_v2_of(args.t1) and hasattr(net1, "stem"):
            z1 = zero_v2_dead_channels(net1=net1)
            mx = max(z1["net1_norm_before"].values())
            print(f"lview_v2 guard: zeroed V1-dead net1 stem columns {z1['net1_cols']} from non-v2 checkpoint {args.t1} (before max norm {mx:.4f} -> 0.0)")
        if args.init and not lview_v2_of(args.init):
            z2 = zero_v2_dead_channels(t2=t2, c_trunk=c_trunk)
            mx = max(z2["t2_norm_before"].values())
            print(f"lview_v2 guard: zeroed V1-dead t2 inp columns {z2['t2_cols']} from non-v2 checkpoint {args.init} (before max norm {mx:.4f} -> 0.0)")
    v1net = RootValue(trunk, t2, args.t1_node) if (args.t1_from_t2 or args.lview) and not args.t1_trunk else net1
    # --t1-node: the position-value output learns the tier-1 targets too
    # (beside the node value at the root, which tier 1 reads).
    pvnet = RootValue(trunk, t2) if args.lview and args.t1_node and not args.t1_trunk else None
    cdf2 = None
    cdf2_file = {"ln": "cdf2.pt", "sh4": "cdf2_sh4.pt", "kth": "cdf2_kth.pt"}[args.cdf2_kind]
    if args.cdf2:
        cdf2 = Cdf2Head(ch, t2.slots, args.cdf2_kind).to(dev)
        src2 = os.path.join(os.path.dirname(args.init), cdf2_file) if args.init else ""
        if src2 and os.path.exists(src2):
            cdf2.load_state_dict(torch.load(src2, map_location=dev))
            print(f"cdf2 head from {src2}")
        else:
            print("cdf2 head from scratch")
    rank = None
    if args.rank_head:
        rank = RankHead(ch).to(dev)
        srcr = os.path.join(os.path.dirname(args.init), "rank.pt") if args.init else ""
        if srcr and os.path.exists(srcr):
            rank.load_state_dict(torch.load(srcr, map_location=dev))
            print(f"rank head from {srcr}")
        else:
            print("rank head from scratch")
    cdf = None
    cdf_file = "cdf.pt" if args.cdf_kind == "bins" else "cdf_sh4.pt"
    if args.cdf:
        cdf = CdfHead(trunk.net.stem[0].out_channels, args.cdf_kind).to(dev)
        src = args.cdf_init or (os.path.join(os.path.dirname(args.init), cdf_file) if args.init else "")
        if src and os.path.exists(src):
            cdf.load_state_dict(torch.load(src, map_location=dev))
            print(f"cdf head from {src}")
        else:
            print("cdf head from scratch")
            cdf.fresh = True

    def save(meta):
        torch.save(net1.state_dict(), os.path.join(args.out, "net.pt"))
        torch.save(t2.state_dict(), os.path.join(args.out, "t2.pt"))
        if cdf is not None:
            torch.save(cdf.state_dict(), os.path.join(args.out, cdf_file))
        if cdf2 is not None:
            torch.save(cdf2.state_dict(), os.path.join(args.out, cdf2_file))
        if rank is not None:
            torch.save(rank.state_dict(), os.path.join(args.out, "rank.pt"))
        export_onnx(trunk, t2, args.out, dev, args.value_prior_tau, args.t1_from_t2, args.t1_node, args.t1_trunk, lview_v2=lview_v2)
        # The tier-1 net alone, as a steps value net (steps-match etc.).
        steps_export_onnx(net1, args.out, dev)
        extra_meta = {}
        if lview_v2:
            extra_meta["lview_v2"] = True
        if args.t1_trunk:
            extra_meta["t1_trunk"] = True
        if _sl.GPOOL:
            extra_meta["gpool"] = True
        if args.lview:
            extra_meta["energy_target"] = args.energy_target
            extra_meta["energy_tau"] = args.energy_tau
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(
                meta | {"t1_arch": args.t1_arch, "arch": args.arch, "t1_from_t2": args.t1_from_t2, "lview": args.lview, "norm": _sl.NORM} | extra_meta,
                f,
                indent=1,
            )

    if args.export_only:
        save({"t1": args.t1, "init": args.init, "export_only": True})
        print(f"exported to {args.out}")
        return
    t0 = time.time()
    tm = json.load(open(os.path.join(args.teacher, "meta.json"))) if args.teacher else {}
    lv_teacher = bool(tm.get("lview"))
    if args.teacher and not lv_teacher:
        recs, kids, old = load_t2(args.data, old=True)
    else:
        recs, kids = load_t2(args.data, sub=args.t2_sub, min_turns=args.t2h_min_turns, drop_t2h_kids=args.t2h_drop_kids)
    harvested = torch.from_numpy(LOAD_T2_HARVESTED.copy()) if len(LOAD_T2_HARVESTED) == len(recs) else torch.zeros(len(recs), dtype=torch.bool)
    if args.t2h_prior_q > 0 or args.t2h_prior_temp != 1.0:
        # Harvested (t2h/) prior targets rewritten (2026-10-26: their tier-1-visits-below targets are peaked -- 2.0
        # visited kids per cell vs 4.4 in rooted records -- and training on them degraded the prior): with
        # --t2h-prior-q TAU, softmax(q / TAU) over the kids with value targets (their deep max-backup values); else
        # visits^(1 / --t2h-prior-temp). Cells with fewer than 2 such kids get no target.
        kids = kids.copy()
        hk = np.repeat(LOAD_T2_HARVESTED[: len(recs)], recs["kids"].astype(np.int64))
        cellkey = np.repeat(np.arange(len(recs), dtype=np.int64), recs["kids"].astype(np.int64)) * 256 + kids["cell"].astype(np.int64)
        _, inv = np.unique(cellkey, return_inverse=True)
        if args.t2h_prior_q > 0:
            ok = hk & (kids["q"] >= 0)
            qmax = np.full(inv.max() + 1, -np.inf)
            np.maximum.at(qmax, inv[ok], kids["q"][ok])
            w = np.where(ok, np.exp((kids["q"] - qmax[inv]) / args.t2h_prior_q), 0.0)
        else:
            ok = hk & (kids["n"] > 0)
            w = np.where(ok, np.power(np.maximum(kids["n"], 0), 1.0 / args.t2h_prior_temp), 0.0)
        cnt = np.bincount(inv, weights=ok.astype(float))
        w = np.where(cnt[inv] >= 2, w, 0.0)
        kids["n"] = np.where(hk, w * 1000.0, kids["n"]).astype(np.float32)
        print(f"t2h prior targets rewritten ({'q tau ' + str(args.t2h_prior_q) if args.t2h_prior_q > 0 else 'visit temp ' + str(args.t2h_prior_temp)}): "
              f"{int(((w > 0) & hk).sum())} harvested kids with targets")
    # Records with prior targets (any kid visits). 2026-10-26: the exclusive large-tree chain had 0.35% (harvested
    # kids carried no visits), so ~2 records per batch trained the tier-2 prior and one round broke the net.
    nk_ = recs["kids"].astype(np.int64)
    has_prior = np.bincount(np.repeat(np.arange(len(recs)), nk_), weights=(kids["n"] > 0).astype(float), minlength=len(recs)) > 0
    prior_share = float(has_prior.mean()) if len(recs) else 0.0
    print(f"tier-2 records with prior targets: {has_prior.sum()} of {len(recs)} ({prior_share:.1%})")
    if prior_share < args.min_prior_share and not args.teacher:
        sys.exit(f"only {prior_share:.2%} of tier-2 records have prior targets (< --min-prior-share {args.min_prior_share}): "
                 "the prior would train on a handful of records per batch")
    ds = T2Set(recs, kids, dev, args.all_visit_targets, t2.slots)
    ds.ranks = None
    ds.kth = None
    if LOAD_T2_KTH is not None and len(LOAD_T2_KTH) == len(kids):
        ds.kth = torch.from_numpy(LOAD_T2_KTH).to(dev)
        print(f"k-th birth targets: {int((~np.isnan(LOAD_T2_KTH[:, 0, 0])).sum())} of {len(kids)} kids, mean births {float((~np.isnan(LOAD_T2_KTH[:, :, 0])).sum(1).mean()):.2f}")
    elif args.cdf2 and args.cdf2_kind == "kth":
        sys.exit("--cdf2-kind kth: no .kth targets in the data (lattice-gen --kth-cdf writes them in t2c/)")
    if LOAD_T2_RANKS is not None and len(LOAD_T2_RANKS) == len(recs):
        ds.ranks = torch.from_numpy(LOAD_T2_RANKS).to(dev)
        print(f"rank targets: {int((~np.isnan(LOAD_T2_RANKS[:, 0])).sum())} records, mean turns {float((~np.isnan(LOAD_T2_RANKS)).sum(1).mean()):.1f}")
    elif rank is not None:
        sys.exit("--rank-head: no .rank targets in the data (lattice-gen --rank-visits writes them in t2r/)")
    tv1 = None
    if lv_teacher:
        # Same view: no side files. Tier 1 (turn-start values, the t1
        # records) matches the teacher's tier 1 too.
        student_norm, _sl.NORM = _sl.NORM, tm.get("norm", "bn")
        tn1 = build_t1(tm["t1_arch"]).to(dev)
        load_lenient(tn1, torch.load(os.path.join(args.teacher, "net.pt"), map_location=dev), "teacher tier 1")
        tch, tbl, thd = parse_arch(tm["arch"])
        tt2 = T2Net(tn1.stem[0].out_channels, tch, tbl, True, thd).to(dev)
        _sl.NORM = student_norm
        load_lenient(tt2, translate_t2(torch.load(os.path.join(args.teacher, "t2.pt"), map_location=dev), True), "teacher tier 2")
        ds.teacher = (Trunk(tn1).eval(), tt2.eval())
        ds.teacher_lview = True
        tv1 = RootValue(ds.teacher[0], tt2, args.t1_node).eval()
    elif args.teacher:
        ds.set_old(old, dev)
        del old
        student_norm, _sl.NORM = _sl.NORM, tm.get("norm", "bn")
        tn1 = build_t1(tm["t1_arch"]).to(dev)
        load_lenient(tn1, torch.load(os.path.join(args.teacher, "net.pt"), map_location=dev), "teacher tier 1")
        tch, tbl, thd = parse_arch(tm["arch"])
        tt2 = T2Net(tn1.stem[0].out_channels, tch, tbl, heads=thd).to(dev)
        _sl.NORM = student_norm
        load_lenient(tt2, torch.load(os.path.join(args.teacher, "t2.pt"), map_location=dev), "teacher tier 2")
        assert tm.get("t1_from_t2"), "teacher's tier-1 value must be its tier-2 root value"
        ds.teacher = (Trunk(tn1).eval(), tt2.eval())
    es = ESet(root_groups(load_energy(args.data), args.energy_min_group_visits), dev) if args.lview else None
    if es is not None:
        eg = torch.arange(es.n, device=dev)
        hoe, tre = eg[eg % args.holdout_every == 0], eg[eg % args.holdout_every != 0]
        print(f"energy: {es.n} groups, {len(es.child)} children ({len(es.child) / max(es.n, 1):.1f}/group)")
    ds.min_support = args.min_cell_support
    dsk = None
    if args.kid_rank_sub:
        krecs, kkids = load_t2(args.data, sub=args.kid_rank_sub)
        dsk = T2Set(krecs, kkids, dev, args.all_visit_targets, t2.slots)
        ik = torch.arange(dsk.n, device=dev)
        hok, trk = ik[ik % args.holdout_every == 0], ik[ik % args.holdout_every != 0]
        print(f"kid rank ({args.kid_rank_sub}): {dsk.n} records, {len(kkids)} kids, {dsk.kqok_frac:.3f} with targets")
    all_idx = torch.arange(ds.n, device=dev)
    ho_mask = (all_idx % args.holdout_every) == 0
    ho, tr = all_idx[ho_mask], all_idx[~ho_mask]
    hv = harvested.to(dev)
    tr_h, tr_o = tr[hv[tr]], tr[~hv[tr]]
    if args.t2h_share > 0:
        print(f"t2h share {args.t2h_share}: {len(tr_h)} harvested / {len(tr_o)} other train records")

    def t2_batch():
        """A tier-2 batch: uniform over the train records, or with --t2h-share that fraction from harvested
        (t2h/) records and the rest from the others, whatever their counts."""
        if args.t2h_share > 0 and len(tr_h) and len(tr_o):
            nh = int(round(args.batch * args.t2h_share))
            return torch.cat([tr_h[torch.randint(len(tr_h), (nh,), device=dev)], tr_o[torch.randint(len(tr_o), (args.batch - nh,), device=dev)]])
        return tr[torch.randint(len(tr), (args.batch,), device=dev)]
    r1, _, nf1 = load_chunks([os.path.join(d, "t1") for d in args.data])
    keep = turn_records(r1)
    print(f"t1: {len(r1)} records, {keep.sum()} turn starts kept")
    r1 = r1[keep]
    xs1 = SparseSet(r1, dev)
    ys1 = torch.from_numpy(r1["target"].astype(np.float32)).to(dev)
    # Unified stepsp::outcome_code at offset 14 (REC_DTYPE "outcome"): bits 0-1 encode
    # 0 = unknown/legacy/unfinished, 1 = loss (0.0), 2 = draw (0.5), 3 = win (1.0).
    out1_np, has_out1_np = _sl.outcome_value(r1)
    has_out1 = torch.from_numpy(has_out1_np).to(dev)
    out1 = torch.from_numpy(out1_np).to(dev)
    if bool(has_out1.any()) or args.outcome_weight > 0.0:
        n_out = int(has_out1.sum().item())
        print(f"t1 outcomes: {n_out} of {len(r1)} records ({n_out / max(len(r1), 1):.1%}) carry real game outcomes (outcome_weight={args.outcome_weight})")
    if cdf is not None and cdf.kind == "sh4" and getattr(cdf, "fresh", False) and len(ys1):
        # A new sh4 head starts at the targets' logit mean and spread.
        z = torch.logit(ys1.clamp(1e-4, 1 - 1e-4))
        with torch.no_grad():
            cdf.fc2.bias.copy_(torch.tensor([z.mean().item(), z.std().log().item(), 0.0, 0.0], device=dev))
    i1 = torch.arange(len(r1), device=dev)
    ho1, tr1 = i1[i1 % args.holdout_every == 0], i1[i1 % args.holdout_every != 0]
    vis1 = torch.from_numpy(r1["visits"].astype(np.float32)).to(dev)
    if args.t1_min_visits:
        tr1 = tr1[vis1[tr1] >= args.t1_min_visits]
        print(f"t1: training on {len(tr1)} targets with at least {args.t1_min_visits} visits")
    ho1r = ho1[vis1[ho1] >= args.t1_root_visits]
    print(
        f"t2: {ds.n} records ({len(kids)} kids, {len(kids) / max(ds.n, 1):.1f}/record), {len(tr)} train; "
        f"t1: {len(r1)} records ({nf1} chunks, visits median {int(np.median(r1['visits'])) if len(r1) else 0}), "
        f"target mean {r1['target'].mean():.3f} std {r1['target'].std():.3f}; load {time.time() - t0:.0f}s"
    )
    print("t2 stages:", np.bincount(ds.stage, minlength=4).tolist())
    print(
        f"value targets: {ds.qok.float().mean().item():.3f} of records, "
        f"{ds.kqok_frac:.3f} of kids (sink-return records {(recs['sink'] == 1).mean():.3f})"
    )

    def holdout():
        # Reported in BCE whatever --value-loss trains with, so runs compare
        # (and the *_bce_excess readouts stay BCE minus the targets' entropy).
        # 2026-11-13 (user): also the value losses minus their targets' entropy (BCE's floor; ~0.57 of the ~0.58
        # BCE is entropy, cap wins being worth 0.75) and as plain MSE: value_excess, node_excess, t1_excess,
        # value_mse, node_mse, t1_mse.
        g, saved = globals(), VALUE_LOSS
        g["VALUE_LOSS"] = "bce"
        try:
            out = holdout_bce()
            for mode, tag in (("bce_excess", "excess"), ("mse_raw", "mse")):
                g["VALUE_LOSS"] = mode
                out |= dict(zip((f"value_{tag}", f"node_{tag}", f"t1_{tag}"), holdout_values()))
            return out
        finally:
            g["VALUE_LOSS"] = saved

    def holdout_values():
        # The tier-2 kid and node value losses and tier 1's, weighted by their target counts, in the current mode.
        trunk.eval()
        t2.eval()
        try:
            with torch.no_grad():
                v = np.zeros(3)
                w = np.zeros(3)
                for i in range(0, len(ho), 4096):
                    _, lv, ln, _, nk, nq = losses(trunk, t2, ds, ho[i : i + 4096], counts=True)
                    v[:2] += np.array([lv.item() * nk, ln.item() * nq])
                    w[:2] += np.array([nk, nq])
                for i in range(0, len(ho1), 8192):
                    b = ho1[i : i + 8192]
                    v[2] += t1_loss(v1net, xs1, ys1, b).item() * len(b)
                    w[2] += len(b)
                return (v / np.maximum(w, 1)).tolist()
        finally:
            trunk.train()
            t2.train()

    def holdout_bce():
        trunk.eval()
        t2.eval()
        out = np.zeros(5)
        with torch.no_grad():
            # Value losses weighted by their (masked) target counts.
            wsum = np.zeros(4)
            c2s = np.zeros(3)
            for i in range(0, len(ho), 4096):
                aux = {}
                lp, lv, ln, h, nk, nq = losses(trunk, t2, ds, ho[i : i + 4096], counts=True, cdf2=cdf2, aux=aux)
                if "cdf2" in aux:
                    c2s += np.array([aux["cdf2"].item() * nk, aux["cdf2_cover"].item() * nk, nk])
                w = np.array([len(ho[i : i + 4096]), nk, nq, len(ho[i : i + 4096])], dtype=float)
                out[:4] += np.array([lp.item(), lv.item(), ln.item(), h.item()]) * w
                wsum += w
            out[:4] /= np.maximum(wsum, 1)
            for i in range(0, len(ho1), 8192):
                out[4] += t1_loss(v1net, xs1, ys1, ho1[i : i + 8192]).item() * len(ho1[i : i + 8192])
            out[4] /= max(len(ho1), 1)
            pv = 0.0
            if pvnet is not None:
                for i in range(0, len(ho1), 8192):
                    pv += t1_loss(pvnet, xs1, ys1, ho1[i : i + 8192]).item() * len(ho1[i : i + 8192])
                pv /= max(len(ho1), 1)
            # The t1 targets' own entropy: the floor of their BCE.
            y = ys1[ho1].clamp(1e-6, 1 - 1e-6)
            h1 = -(y * y.log() + (1 - y) * (1 - y).log()).mean().item() if len(ho1) else 0.0
            ex = {}
            if len(ho1r):
                # The same on the deepest targets alone (searched roots).
                lr = sum(t1_loss(v1net, xs1, ys1, ho1r[i : i + 8192]).item() * len(ho1r[i : i + 8192]) for i in range(0, len(ho1r), 8192))
                yr = ys1[ho1r].clamp(1e-6, 1 - 1e-6)
                hr = -(yr * yr.log() + (1 - yr) * (1 - yr).log()).mean().item()
                ex["t1_root_bce_excess"] = lr / len(ho1r) - hr
            ho1o = ho1[has_out1[ho1]]
            if len(ho1o):
                omse = sum(
                    (torch.sigmoid(v1net(xs1.dense(ho1o[i : i + 8192]))) - out1[ho1o[i : i + 8192]]).pow(2).sum().item()
                    for i in range(0, len(ho1o), 8192)
                )
                ex["t1_outcome_mse"] = omse / len(ho1o)
            if es is not None and len(hoe):
                ce = hf = 0.0
                for i in range(0, len(hoe), 128):
                    c_, h_ = energy_loss(trunk, t2, es, hoe[i : i + 128], max_kids=args.energy_chunk_kids)
                    ce += c_.item() * len(hoe[i : i + 128])
                    hf += h_.item() * len(hoe[i : i + 128])
                ex |= {"energy": ce / len(hoe), "energy_excess": (ce - hf) / len(hoe)}
                sh = sum(energy_sharpness(trunk, t2, es, hoe[i : i + 128], args.energy_chunk_kids) for i in range(0, len(hoe), 128))
                ex |= {k: (sh[j] / len(hoe)).item() for j, k in enumerate(("e_p_top", "e_p_top10", "e_top1_agree", "e_p_one_visit", "e_sd", "e_p_topfam", "e_topfam_agree"))}
        trunk.train()
        t2.train()
        o = out
        if pvnet is not None:
            ex["pos_value_bce_excess"] = pv - h1
        if cdf2 is not None and c2s[2] > 0:
            ex["cdf2_loss"], ex["cdf2_cover1"] = c2s[0] / c2s[2], c2s[1] / c2s[2]
        if dsk is not None and len(hok):
            trunk.eval()
            t2.eval()
            with torch.no_grad():
                acc = np.zeros(3)
                for i in range(0, len(hok), 2048):
                    acc += np.array([x.item() for x in kid_rank_loss(trunk, t2, dsk, hok[i : i + 2048], args.kid_rank_tau)]) * len(hok[i : i + 2048])
                acc /= len(hok)
                ex |= {"kid_rank": acc[0], "kid_abs": acc[1], "kid_node": acc[2]}
            trunk.train()
            t2.train()
        if cdf is not None and len(ho1):
            with torch.no_grad():
                trunk.eval()
                ex["cdf"] = sum(cdf_loss(trunk, cdf, xs1, ys1, ho1[i : i + 8192]).item() * len(ho1[i : i + 8192]) for i in range(0, len(ho1), 8192)) / len(ho1)
                trunk.train()
        return {"prior": o[0], "prior_excess": o[0] - o[3], "value": o[1], "node": o[2], "t1_bce_excess": o[4] - h1} | ex

    base = holdout()
    print("holdout before:", json.dumps(base))
    if args.dump_preds:
        trunk.eval()
        t2.eval()
        nv, kv = [], []
        with torch.no_grad():
            for i in range(0, ds.n, 4096):
                idx = all_idx[i : i + 4096]
                h, _ = trunk(dense(ds.ract[idx], ds.rn[idx], ds.rscal[idx]))
                _, vlog, v, _ = t2(h, dense(ds.nact[idx], ds.nn[idx], ds.nscal[idx]))
                rec_of, kid = ds.batch(idx)
                nv.append(torch.sigmoid(v).cpu().numpy())
                kv.append(torch.sigmoid(vlog[rec_of, ds.kflat[kid].long()]).cpu().numpy())
        np.savez(args.dump_preds, nv=np.concatenate(nv), kv=np.concatenate(kv), q=recs["q"], n=recs["n"], nkids=recs["kids"],
                 stage=recs["stage"], sink=recs["sink"], turn=recs["turn"], kq=kids["q"], kn=kids["n"])
        print("predictions saved to", args.dump_preds)
        return
    mem("load + holdout before")
    if args.average:
        # The mean of the given nets' weights (float tensors; the rest, e.g.
        # BatchNorm's batch counter, from the first); BatchNorm statistics are
        # re-estimated below rather than averaged.
        with torch.no_grad():
            for m, f in ((net1, "net.pt"), (t2, "t2.pt")):
                sds = [torch.load(os.path.join(d, f), map_location=dev) for d in args.average]
                if f == "net.pt" and isinstance(net1, PosNet):
                    sds = [pos_from_res(x) for x in sds]
                if f == "t2.pt":
                    sds = [translate_t2(x, args.lview) for x in sds]
                avg = {k: (torch.stack([x[k].float() for x in sds]).mean(0).to(v.dtype) if v.dtype.is_floating_point else v) for k, v in sds[0].items()}
                m.load_state_dict(avg)
        print(f"averaged {len(args.average)} nets: {' '.join(args.average)}")
        args.epochs = 0
    w0 = {k: v.detach().clone() for k, v in list(net1.state_dict().items()) + [("t2." + k, v) for k, v in t2.state_dict().items()]}
    if args.energy_only:
        for p in list(net1.parameters()) + list(t2.parameters()):
            p.requires_grad_(False)
        params = list(t2.ehead.parameters())
        for p in params:
            p.requires_grad_(True)
        args.bn_recal = 0
    elif args.freeze_trunk:
        for p in trunk.parameters():
            p.requires_grad_(False)
        params = list(t2.parameters())
    else:
        params = list(t2.parameters()) + list(net1.parameters())
    groups = [{"params": params, "lr": args.lr}]
    if cdf is not None:
        # Its own rate: Adam ignores the loss weight, and the head starts
        # from scratch.
        groups.append({"params": list(cdf.parameters()), "lr": args.cdf_lr})
    if cdf2 is not None:
        groups.append({"params": list(cdf2.parameters()), "lr": args.cdf_lr})
    if rank is not None:
        groups.append({"params": list(rank.parameters()), "lr": args.cdf_lr})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    steps = 0 if args.average else max(int(args.epochs * len(tr) / args.batch), 1)
    if not args.average and args.steps_from == "other" and args.t2h_share > 0 and len(tr_h) and len(tr_o):
        steps = max(int(args.epochs * len(tr_o) / (args.batch * (1 - args.t2h_share))), 1)
    if args.energy_only:
        steps = max(int(args.epochs * len(tre) / args.energy_batch), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=max(steps, 1), pct_start=0.05)
    trunk.train(not args.freeze_trunk)
    t2.train()
    bn_all = [m for m in list(net1.modules()) + list(t2.modules()) if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if args.freeze_bn:
        for m in bn_all:
            m.eval()
    if args.energy_only:
        trunk.eval()
        t2.eval()
    def cdf_val():
        """The --cdf / --cdf2 heads' losses on held-out records (eval mode)."""
        out = {}
        with torch.no_grad():
            if cdf is not None and len(ho1):
                out["cdf"] = cdf_loss(trunk, cdf, xs1, ys1, ho1[:8192]).item()
            if (cdf2 is not None or rank is not None) and len(ho):
                mods = list(trunk.modules()) + list(t2.modules())
                modes = [m.training for m in mods]
                trunk.eval()
                t2.eval()
                aux = {}
                hr = ho
                if rank is not None and ds.ranks is not None:
                    # Held-out records with rank targets first (they may be a small share).
                    hm = ~torch.isnan(ds.ranks[ho, 0].float())
                    hr = torch.cat([ho[hm], ho[~hm]])
                losses(trunk, t2, ds, hr[:2048], cdf2=cdf2, aux=aux, rank=rank)
                for m, t in zip(mods, modes):
                    m.training = t
                if "cdf2" in aux:
                    out["cdf2"] = aux["cdf2"].item()
                if "rank" in aux:
                    out["rank"] = aux["rank"].item()
        return out

    # Early stopping for the distribution heads: each keeps its best held-out state of this run.
    cdf_heads = {k: h for k, h in (("cdf", cdf), ("cdf2", cdf2), ("rank", rank)) if h is not None}
    cdf_best = {}
    if args.cdf_eval_every > 0 and cdf_heads:
        for k, v in cdf_val().items():
            cdf_best[k] = (v, 0, copy.deepcopy(cdf_heads[k].state_dict()))
    # Checkpoints (2026-10-28: a 3 h distillation was killed to reprioritize the GPU and had to restart from scratch).
    ckpt = os.path.join(args.out, "ckpt.pt")
    mods = {k: m for k, m in (("net1", net1), ("t2", t2), ("cdf", cdf), ("cdf2", cdf2), ("rank", rank)) if m is not None}
    sig = {"steps": steps, "batch": args.batch, "seed": args.seed, "lr": args.lr, "t1_arch": args.t1_arch, "arch": args.arch,
           "norm": _sl.NORM, "gpool": _sl.GPOOL, "lview_v2": lview_v2, "t1_trunk": args.t1_trunk, "outcome_weight": args.outcome_weight,
           "energy_target": args.energy_target, "energy_tau": args.energy_tau,
           "data": [os.path.abspath(d) for d in args.data], "t2_sub": args.t2_sub, "teacher": args.teacher}
    start = 0
    if args.ckpt_every > 0 and os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        if c["sig"] == sig:
            for k, m in mods.items():
                m.load_state_dict(c["mods"][k])
            opt.load_state_dict(c["opt"])
            sched.load_state_dict(c["sched"])
            cdf_best = c["cdf_best"]
            # RNG states are CPU ByteTensors (map_location moved them; 2026-10-29: every resume failed).
            torch.set_rng_state(c["rng"].cpu())
            if c["cuda_rng"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(c["cuda_rng"].cpu())
            start = c["step"]
            print(f"resumed from {ckpt} at step {start}/{steps}", flush=True)
        else:
            print(f"ignoring {ckpt}: a different run ({ {k: (c['sig'].get(k), v) for k, v in sig.items() if c['sig'].get(k) != v} })", flush=True)

    def save_ckpt(step):
        tmp = ckpt + ".tmp"
        torch.save({"sig": sig, "step": step, "mods": {k: m.state_dict() for k, m in mods.items()}, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "cdf_best": cdf_best, "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, tmp)
        os.replace(tmp, ckpt)

    t0 = time.time()
    for step in range(start, steps):
        if args.ckpt_every > 0 and step > start and step % args.ckpt_every == 0:
            save_ckpt(step)
        if args.energy_only:
            opt.zero_grad(set_to_none=True)
            le, _ = energy_loss(trunk, t2, es, tre[torch.randint(len(tre), (args.energy_batch,), device=dev)], False,
                                max_kids=args.energy_chunk_kids, backward_scale=1.0)
            opt.step()
            sched.step()
            if step % max(steps // 10, 1) == 0 or step == steps - 1:
                print(f"step {step}/{steps} energy {le.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
            continue
        idx = t2_batch()
        aux2 = {}
        lp, lv, ln, _ = losses(trunk, t2, ds, idx, grad_trunk=not (args.freeze_trunk or args.t2_detach), cdf2=cdf2, aux=aux2, rank=rank)
        lc = None
        if tv1 is not None:
            b1 = tr1[torch.randint(len(tr1), (args.t1_batch,), device=dev)]
            x1 = xs1.dense(b1)
            with torch.no_grad():
                y1 = torch.sigmoid(tv1(x1))
            l1 = vloss(v1net(x1), y1)
            if pvnet is not None:
                l1 = l1 + vloss(pvnet(x1), y1)
        elif args.teacher:
            l1 = ds.last_root
        elif args.freeze_trunk:
            l1 = torch.zeros((), device=dev)
        else:
            b1 = tr1[torch.randint(len(tr1), (args.t1_batch,), device=dev)] if len(tr1) else None
            l1 = t1_loss(v1net, xs1, ys1, b1, out1, has_out1, args.outcome_weight) if len(tr1) else torch.zeros((), device=dev)
            if pvnet is not None and len(tr1):
                l1 = l1 + t1_loss(pvnet, xs1, ys1, b1, out1, has_out1, args.outcome_weight)
            if cdf is not None and len(tr1):
                lc = cdf_loss(trunk, cdf, xs1, ys1, b1)
        le = torch.zeros((), device=dev)
        # Before the energy loss: its chunks back-propagate as they go.
        opt.zero_grad(set_to_none=True)
        if es is not None and len(tre):
            le, _ = energy_loss(trunk, t2, es, tre[torch.randint(len(tre), (args.energy_batch,), device=dev)], not (args.freeze_trunk or args.t2_detach),
                                max_kids=args.energy_chunk_kids, backward_scale=args.energy_weight)
        loss = args.prior_weight * lp + args.value_weight * (lv + ln) + args.t1_weight * l1 + args.energy_weight * le
        if lc is not None:
            loss = loss + args.cdf_weight * lc
        if "cdf2" in aux2:
            loss = loss + args.cdf_weight * aux2["cdf2"]
        if "rank" in aux2:
            loss = loss + args.cdf_weight * aux2["rank"]
        lk = None
        if dsk is not None and len(trk):
            lk = kid_rank_loss(trunk, t2, dsk, trk[torch.randint(len(trk), (args.kid_rank_batch,), device=dev)], args.kid_rank_tau,
                               grad_trunk=not (args.freeze_trunk or args.t2_detach))
            loss = loss + args.kid_rank_weight * lk[0] + args.kid_abs_weight * lk[1] + args.value_weight * lk[2]
        loss.backward()
        opt.step()
        sched.step()
        if step % max(steps // 10, 1) == 0 or step == steps - 1:
            cdf_s = (f" kid_rank {lk[0].item():.4f} kid_abs {lk[1].item():.4f} kid_node {lk[2].item():.4f}" if lk is not None else "") + (f" cdf {lc.item():.4f}" if lc is not None else "") + (f" cdf2 {aux2['cdf2'].item():.4f} cover {aux2['cdf2_cover'].item():.3f}" if "cdf2" in aux2 else "") + (f" rank {aux2['rank'].item():.4f} cover {aux2['rank_cover'].item():.3f}" if "rank" in aux2 else "")
            print(f"step {step}/{steps} prior {lp.item():.4f} value {lv.item():.4f} node {ln.item():.4f} t1 {l1.item():.4f} energy {le.item():.4f}{cdf_s} ({time.time() - t0:.0f}s)", flush=True)
        if cdf_best and ((step + 1) % args.cdf_eval_every == 0 or step == steps - 1):
            for k, v in cdf_val().items():
                if v < cdf_best[k][0]:
                    cdf_best[k] = (v, step + 1, copy.deepcopy(cdf_heads[k].state_dict()))
    if os.path.exists(ckpt):
        os.remove(ckpt)
    for k, (v, st, sd) in cdf_best.items():
        cdf_heads[k].load_state_dict(sd)
        print(f"{k} head: best held-out {v:.4f} at step {st} of {steps}")
    if args.kth_dump and cdf2 is not None and cdf2.kind == "kth" and ds.kth is not None:
        mods_ = list(trunk.modules()) + list(t2.modules())
        modes_ = [m.training for m in mods_]
        trunk.eval()
        t2.eval()
        outs, tg, cells, kv = [], [], [], []
        with torch.no_grad():
            for i in range(0, len(ho), 2048):
                idx_ = ho[i : i + 2048]
                # The kids' prior logits, value logits and the node's value logit too (tier 2's ranking today).
                h_, _ = trunk(dense(ds.ract[idx_], ds.rn[idx_], ds.rscal[idx_]))
                lg_, vl_, v_, _ = t2(h_, dense(ds.nact[idx_], ds.nn[idx_], ds.nscal[idx_]))
                rec_of_, kid_ = ds.batch(idx_)
                fl_ = ds.kflat[kid_].long()
                kv.append(torch.stack([lg_[rec_of_, fl_], vl_[rec_of_, fl_], v_.reshape(-1)[rec_of_]], 1).float().cpu().numpy())
                outs.append(cdf2(t2.last_y)[rec_of_, fl_].float().cpu().numpy())
                tg.append(ds.kth[kid_].float().cpu().numpy())
                cells.append(np.stack([(idx_[rec_of_]).cpu().numpy(), ds.kcell[kid_].long().cpu().numpy()], 1))
        for m, t_ in zip(mods_, modes_):
            m.training = t_
        np.savez_compressed(args.kth_dump, out=np.concatenate(outs), target=np.concatenate(tg), rec_cell=np.concatenate(cells), kid=np.concatenate(kv))
        print(f"kth dump: {sum(len(o) for o in outs)} held-out kids -> {args.kth_dump}")
    if args.bn_recal > 0 and not args.freeze_bn:
        # BatchNorm's moving estimate (momentum 0.1) follows the last few
        # dozen batches; a rare feature's channel then gets a near-zero
        # variance and the net breaks at inference (2026-10-05: training at
        # lr 1e-8 alone cost gen 45 0.30 vs itself). Re-estimate exactly:
        # a cumulative average over many batches of both streams.
        mem("training steps")
        bns = [m for m in list(net1.modules()) + list(t2.modules()) if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d)]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
        trunk.train()
        t2.train()
        dsb = ds
        if args.bn_recal_sub:
            br, bk = load_t2(args.data, sub=args.bn_recal_sub)
            dsb = T2Set(br, bk, dev, args.all_visit_targets, t2.slots)
            print(f"BatchNorm re-estimate: tier-2 batches from {args.bn_recal_sub} ({dsb.n} records)")
        with torch.no_grad():
            for _ in range(args.bn_recal):
                idx = t2_batch() if dsb is ds else torch.randint(dsb.n, (args.batch,), device=dev)
                losses(trunk, t2, dsb, idx)
                if len(tr1):
                    v1net(xs1.dense(tr1[torch.randint(len(tr1), (args.t1_batch,), device=dev)]))
                if es is not None and len(tre):
                    energy_loss(trunk, t2, es, tre[torch.randint(len(tre), (args.energy_recal_batch or args.energy_batch,), device=dev)],
                                max_kids=args.energy_recal_kids or None)
        for m in bns:
            m.momentum = 0.1
        print(f"BatchNorm statistics re-estimated over {args.bn_recal} batches")
        mem("BatchNorm re-estimate")
    if args.anchor > 0:
        a = args.anchor
        with torch.no_grad():
            for m, pre in ((net1, ""), (t2, "t2.")):
                sd = m.state_dict()
                for k, v in sd.items():
                    if v.dtype.is_floating_point:
                        v.mul_(1 - a).add_(w0[pre + k], alpha=a)
    final = holdout()
    print("holdout after:", json.dumps(final))
    mem("holdout after")
    save(
        {
            "t1": args.t1,
            "init": args.init,
            "data": args.data,
            "records": ds.n,
            "t1_records": len(r1),
            "holdout_before": base,
            "holdout": final,
            "average": args.average,
            "steps": steps,
            "train_seconds": time.time() - t0,
        }
    )
    print("final", json.dumps({"holdout": final, "records": ds.n, "t1_records": len(r1), "steps": steps}))
    mem("save + export")


if __name__ == "__main__":
    main()
