"""Value nets for the best-first step search (docs/minions-steps.md).

Reads the `MSTP` record chunks written by `minions-engine steps-selfplay`
(layout in crates/games/minions/src/stepsp.rs), trains a value net on the
backed-up search values, and exports it to ONNX with input `x` [B, 1241] --
the 1225 sparse 0/1 features (`plane * 49 + cell`) followed by 16 scalars,
exactly `bfs::dense_features` -- and output `v` [B], a win probability.

Architectures (`--arch`):
  mlp:<h1>,<h2>,...   dense MLP; the first layer is the NNUE accumulator
  res:<ch>x<blocks>   conv ResNet over the 25 feature planes + 16 broadcast scalars
  fcres:<ch>x<blocks> a fully connected first layer 1241 -> 49*ch, then the ResNet

Example:
  python minions_steps_learner.py --data data/models/minions/steps/data/gen0 \
      --arch res:64x6 --out data/models/minions/steps/nets/res64x6
"""

import argparse
import copy
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Board side: 7, or 10 for the board10 build (2026-11-10; MINIONS_N=10 in its scripts).
N = int(os.environ.get("MINIONS_N", "7"))
CELLS = N * N
# 12 unit planes, graveyards, 4 decision markers, then (from 2026-09-27) the
# fated enemies: killed, unsummoned, and a one-hot of the unit removed (6),
# plus (from Step 2 water) plane 25 = water (P_WATER / LV_WATER).
# Mirrors steps.rs (SPARSE_PLANES, P_*). Records written before the fated
# or water planes existed read unchanged: their indices are all below plane 25.
SPARSE_PLANES = 26
SPARSE_DIM = SPARSE_PLANES * CELLS  # 1274 at 7x7, 2600 at 10x10
N_SCALARS_S16 = 16
N_SCALARS = 22
N_MP_SCALARS = N_SCALARS - N_SCALARS_S16
VALID_N_SCALARS = (N_SCALARS_S16, N_SCALARS)
DENSE_DIM_S16 = SPARSE_DIM + N_SCALARS_S16  # 1290 at 7x7, 2616 at 10x10
DENSE_DIM = SPARSE_DIM + N_SCALARS  # 1296 at 7x7, 2622 at 10x10
MAX_ACTIVE = 96 if N == 7 else 192  # steps.rs (board10: 192; unchanged for Step-1 binary compat)
REC_BYTES_S16 = 16 + 2 * MAX_ACTIVE + 4 * N_SCALARS_S16  # 272 at 7x7, 464 at 10x10 (legacy 16-scalar)
REC_BYTES = 16 + 2 * MAX_ACTIVE + 4 * N_SCALARS  # 296 at 7x7, 488 at 10x10 (stepsp.rs)


def _make_rec_dtype(n_scalars):
    return np.dtype(
        [
            ("n_active", "u1"),
            ("stage", "u1"),
            ("visits", "<u2"),
            ("target", "<f4"),
            ("prior", "<f4"),
            ("turn", "<u2"),
            # Game result for the record's mover: bits 0-1 (1 loss, 2 draw, 3 win,
            # 0 unknown), bits 2-15 turns to the game's end (stepsp::outcome_code).
            ("outcome", "<u2"),
            ("active", "<u2", (MAX_ACTIVE,)),
            ("scalars", "<f4", (n_scalars,)),
        ]
    )


REC_DTYPE_S16 = _make_rec_dtype(N_SCALARS_S16)
REC_DTYPE = _make_rec_dtype(N_SCALARS)
assert REC_DTYPE_S16.itemsize == REC_BYTES_S16
assert REC_DTYPE.itemsize == REC_BYTES


def upcast_mp_scalars(sc16, turn=None, exact_turn=False):
    """Exact 1-pt ground truth upcast from [..., 16] -> [..., 22]:
      sc[16] = float(turn == 0) when exact_turn=True and turn is provided (MLT2 only,
               where `turn` is real `base.turn`), else 0.0 (MSTP stores saturated
               `virtual_turn()`, and MLTE/MLTO have `sc[12] >= 1.0` on >50% of mid-game
               records when `turns_left >= 30`)
      sc[17:19] = 1.0 / 3.0 (pts_left_me = 1/3, pts_left_opp = 1/3)
      sc[19:22] = 0.0       (diff = 0, me_gt1 = 0, opp_gt1 = 0)
    """
    sc16 = np.asarray(sc16, dtype=np.float32)
    assert sc16.shape[-1] == N_SCALARS_S16, sc16.shape
    out = np.empty(sc16.shape[:-1] + (N_SCALARS,), dtype=np.float32)
    out[..., :N_SCALARS_S16] = sc16
    if exact_turn and turn is not None:
        out[..., 16] = (np.asarray(turn) == 0).astype(np.float32)
    else:
        out[..., 16] = np.float32(0.0)
    out[..., 17] = np.float32(1.0 / 3.0)
    out[..., 18] = np.float32(1.0 / 3.0)
    out[..., 19:22] = np.float32(0.0)
    return out


def load_chunks(dirs, max_records=None, holdout_every=0, n_scalars=N_SCALARS):
    """Records from every chunk; with `holdout_every` > 0, every that-many-th
    file goes to a separate holdout set (whole files, so held-out positions
    come from other games than the training ones). Auto-detects 16-scalar
    (`REC_BYTES_S16`) and 22-scalar (`REC_BYTES`) chunks by header `rec_bytes`
    and upcasts legacy 16-scalar records with exact 1-pt ground truth when
    `n_scalars == 22`."""
    n_scalars = int(n_scalars)
    assert n_scalars in VALID_N_SCALARS, n_scalars
    target_dtype = REC_DTYPE_S16 if n_scalars == N_SCALARS_S16 else REC_DTYPE
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, "chunk_*.bin")))
    counts = []
    rec_bytes_list = []
    for f in files:
        with open(f, "rb") as fh:
            head = fh.read(16)
        assert head[:4] == b"MSTP", f
        ver, count, rb = np.frombuffer(head[4:], "<u4")
        rb = int(rb)
        assert rb in (REC_BYTES_S16, REC_BYTES), (f, rb)
        counts.append(int(count))
        rec_bytes_list.append(rb)
    held_out = [bool(holdout_every) and fi % holdout_every == holdout_every - 1 for fi in range(len(files))]
    # Read straight into the final arrays (one copy when matching target width).
    recs = np.empty(sum(c for c, h in zip(counts, held_out) if not h), target_dtype)
    held = np.empty(sum(c for c, h in zip(counts, held_out) if h), target_dtype)
    pos = [0, 0]
    for f, count, rb, h in zip(files, counts, rec_bytes_list, held_out):
        dest = held if h else recs
        sl = dest[pos[h] : pos[h] + count]
        if count > 0:
            if rb == target_dtype.itemsize:
                view = sl.view(np.uint8)
                with open(f, "rb") as fh:
                    fh.seek(16)
                    got = fh.readinto(view)
                assert got == count * rb, (f, got)
            elif rb == REC_BYTES_S16 and n_scalars == N_SCALARS:
                tmp = np.empty(count, REC_DTYPE_S16)
                with open(f, "rb") as fh:
                    fh.seek(16)
                    got = fh.readinto(tmp.view(np.uint8))
                assert got == count * rb, (f, got)
                for k in REC_DTYPE_S16.names:
                    if k != "scalars":
                        sl[k] = tmp[k]
                sl["scalars"] = upcast_mp_scalars(tmp["scalars"], turn=tmp["turn"], exact_turn=False)
            else:
                assert rb == REC_BYTES and n_scalars == N_SCALARS_S16, (f, rb, n_scalars)
                tmp = np.empty(count, REC_DTYPE)
                with open(f, "rb") as fh:
                    fh.seek(16)
                    got = fh.readinto(tmp.view(np.uint8))
                assert got == count * rb, (f, got)
                for k in REC_DTYPE.names:
                    if k != "scalars":
                        sl[k] = tmp[k]
                sl["scalars"] = tmp["scalars"][:, :N_SCALARS_S16]
        pos[h] += count
    if max_records and len(recs) > max_records:
        # A uniform sample: truncating would drop the newest generations.
        keep = np.random.default_rng(0).choice(len(recs), max_records, replace=False)
        keep.sort()
        recs = recs[keep]
    return recs, held, len(files)


class SparseSet:
    """Records kept as active-index lists on the device, densified per batch:
    ~200 B per record instead of 3.4 KB dense (6M records would be 20 GB)."""

    def __init__(self, recs, dev):
        n = len(recs)
        self.n_scalars = int(recs["scalars"].shape[1]) if n > 0 else int(recs.dtype["scalars"].shape[0])
        self.dense_dim = SPARSE_DIM + self.n_scalars
        # Indices are below 2^15, so the u16 field moves as int16 unchanged.
        # Inactive slots point at a spare column that is dropped after the
        # scatter; they are masked on the device in slices (the host-side
        # int64 copy of 12M x 96 indices was most of the learner's load time).
        self.act = torch.from_numpy(np.ascontiguousarray(recs["active"]).view(np.int16)).to(dev)
        cnt = torch.from_numpy(np.ascontiguousarray(recs["n_active"])).to(dev)
        slots = torch.arange(MAX_ACTIVE, device=dev)[None, :]
        for i in range(0, n, 1 << 20):
            a = self.act[i : i + (1 << 20)]
            a.masked_fill_(slots >= cnt[i : i + (1 << 20), None].long(), self.dense_dim)
        self.scal = torch.from_numpy(recs["scalars"].astype(np.float32)).to(dev)
        self.n = n

    def __len__(self):
        return self.n

    def dense(self, idx):
        a = self.act[idx].long()
        x = torch.zeros(len(a), self.dense_dim + 1, device=a.device)
        x.scatter_(1, a, 1.0)
        x = x[:, : self.dense_dim]
        x[:, SPARSE_DIM:] = self.scal[idx]
        return x


# Global pooling bias / multiplicative SE gate in every ResBlock built while set (--gpool / --gpool-se).
GPOOL = False
GPOOL_SE = False


# Normalization of every net built while this is set (the lattice learner's --norm; 2026-10-28, after KataGo's norm
# kinds): "bn" = BatchNorm, post-activation blocks (every net before this). The others have NO batch statistics:
# pre-activation blocks (norm, ReLU, conv twice, plus the input) whose norms are per-channel affine maps, and a final
# norm + ReLU at the trunk's end (init_trunk):
#   fixup     block convs scaled 1/sqrt(blocks) (first) and zero (second) at initialization
#   fixscale  a fixed factor 1/sqrt(i+1) on block i's first norm (1/sqrt(blocks+1) on the final one) bounds the growth
#             of the residual stream
#   onenorm   fixscale, but the trunk's final norm is a BatchNorm (KataGo's fixscaleonenorm)
NORM = "bn"


class Affine2d(nn.Module):
    """A per-channel affine map times a fixed scale: the norm of a net without batch statistics."""

    def __init__(self, ch, scale=1.0):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, ch, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, ch, 1, 1))
        self.register_buffer("scale", torch.tensor(float(scale)))

    def forward(self, x):
        return x * (self.gamma * self.scale) + self.beta


def norm2d(ch):
    """A stem's or head's norm."""
    return nn.BatchNorm2d(ch) if NORM == "bn" else Affine2d(ch)


class TrunkFinal(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def forward(self, x):
        return F.relu(self.norm(x))


def init_trunk(blocks, ch):
    """With NORM != "bn": KataGo's initialization of the residual blocks (truncated normal, std sqrt(2 / fan_in)
    before the scaling), and the final norm + ReLU appended to the trunk."""
    if NORM == "bn":
        return blocks
    res = [b for b in blocks if isinstance(b, ResBlock)]
    with torch.no_grad():
        for i, b in enumerate(res):
            for c in (b.c1, b.c2):
                std = math.sqrt(2.0 / c.weight[0].numel()) / 0.87962566103423978
                nn.init.trunc_normal_(c.weight, std=std, a=-2 * std, b=2 * std)
            if NORM == "fixup":
                b.c1.weight.mul_(1 / math.sqrt(len(res)))
                b.c2.weight.zero_()
            else:
                b.n1.scale.fill_(1 / math.sqrt(i + 1))
    final = nn.BatchNorm2d(ch) if NORM == "onenorm" else Affine2d(ch, 1.0 if NORM == "fixup" else 1 / math.sqrt(len(res) + 1))
    return nn.Sequential(*blocks, TrunkFinal(final))


class ResBlock(nn.Module):
    def __init__(self, ch, gpool=None, gpool_se=None):
        super().__init__()
        self.pre = NORM != "bn"
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        if self.pre:
            self.n1, self.n2 = Affine2d(ch), Affine2d(ch)
        else:
            self.b1 = nn.BatchNorm2d(ch)
            self.b2 = nn.BatchNorm2d(ch)
        # Global pooling bias (KataGo; 2026-10-27): the first conv's output, mean- and max-pooled over the board,
        # gives a per-channel bias before the second conv. Zero-initialized: a net without it loads unchanged.
        self.gp = None
        if GPOOL if gpool is None else gpool:
            self.gp = nn.Linear(2 * ch, ch)
            nn.init.zeros_(self.gp.weight)
            nn.init.zeros_(self.gp.bias)
        # Multiplicative SE gate (--gpool-se): y * (1 + tanh(se(pool))). Zero-initialized: exact identity at step 0.
        self.se = None
        if GPOOL_SE if gpool_se is None else gpool_se:
            self.se = nn.Linear(2 * ch, ch)
            nn.init.zeros_(self.se.weight)
            nn.init.zeros_(self.se.bias)

    def _apply_pool(self, y):
        if self.gp is not None or self.se is not None:
            pool = torch.cat([y.mean((2, 3)), y.amax((2, 3))], 1)
            if self.gp is not None:
                y = y + self.gp(pool)[:, :, None, None]
            if self.se is not None:
                y = y * (1.0 + torch.tanh(self.se(pool))[:, :, None, None])
        return y

    def forward(self, x):
        if self.pre:
            y = self._apply_pool(F.relu(self.n2(self.c1(F.relu(self.n1(x))))))
            return x + self.c2(y)
        y = self._apply_pool(F.relu(self.b1(self.c1(x))))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class RMSNorm(nn.Module):
    def __init__(self, ch, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(ch))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope2d(n, head_dim, base=100.0):
    """Axial 2D rotary embedding tables for an n x n board, one token per cell (row-major): the first half of a
    head's dims rotate with the row, the second with the column. Returns cos, sin [n*n, head_dim]."""
    half = head_dim // 2
    assert half % 2 == 0, head_dim
    freq = base ** (-torch.arange(0, half, 2, dtype=torch.float32) / half)  # [half/2]
    r = torch.arange(n, dtype=torch.float32).repeat_interleave(n)
    c = torch.arange(n, dtype=torch.float32).repeat(n)
    ang = torch.cat([torch.outer(r, freq), torch.outer(c, freq)], 1)  # [n*n, half]
    ang = torch.cat([ang, ang], 1)  # pairs (i, i + head_dim/2) share an angle
    return ang.cos(), ang.sin()


class TfBlock(nn.Module):
    """A transformer block on the board image (2026-10-28; KataGo moved to transformers in 2026: cells as tokens,
    RoPE, gated FFN, no batch statistics): pre-norm RMSNorm, multi-head self-attention over the cells with axial 2D
    RoPE, then a SwiGLU FFN. Takes and returns [B, C, H, W] like a ResBlock. The output projections start at zero,
    so a fresh block is the identity."""

    def __init__(self, ch, heads=4, ffn_mult=8 / 3):
        super().__init__()
        assert ch % heads == 0, (ch, heads)
        self.heads, self.hd = heads, ch // heads
        self.n1, self.n2 = RMSNorm(ch), RMSNorm(ch)
        self.qkv = nn.Linear(ch, 3 * ch, bias=False)
        self.o = nn.Linear(ch, ch, bias=False)
        hid = int(round(ch * ffn_mult / 8)) * 8
        self.up = nn.Linear(ch, 2 * hid, bias=False)
        self.down = nn.Linear(hid, ch, bias=False)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.down.weight)
        cos, sin = rope2d(N, self.hd)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        # rot() as one matmul (the ONNX export: no slices and concats): x @ rmat = cat(-x[h:], x[:h]).
        h = self.hd // 2
        rmat = torch.zeros(self.hd, self.hd)
        rmat[torch.arange(h) + h, torch.arange(h)] = -1.0
        rmat[torch.arange(h), torch.arange(h) + h] = 1.0
        self.register_buffer("rmat", rmat, persistent=False)

    def rot(self, x):
        h = self.hd // 2
        return x * self.cos + torch.cat([-x[..., h:], x[..., :h]], -1) * self.sin

    def forward_export(self, x):
        """forward() for the ONNX export, with constant shapes but the batch (2026-10-29: the dynamic-shape plumbing
        made T's tier-1 graph 2090 nodes vs the ResNet's 200)."""
        c, nt = self.heads * self.hd, N * N
        t = x.reshape(-1, c, nt).transpose(1, 2)
        qkv = self.qkv(self.n1(t)).reshape(-1, nt, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.cos + (q @ self.rmat) * self.sin
        k = k * self.cos + (k @ self.rmat) * self.sin
        y = torch.softmax(q @ k.transpose(-1, -2) * self.hd ** -0.5, -1) @ v
        t = t + self.o(y.transpose(1, 2).reshape(-1, nt, c))
        g, u = self.up(self.n2(t)).chunk(2, -1)
        t = t + self.down(F.silu(g) * u)
        return t.transpose(1, 2).reshape(-1, c, N, N)

    def forward(self, x):
        if torch.onnx.is_in_onnx_export():
            return self.forward_export(x)
        b, c, hh, ww = x.shape
        t = x.flatten(2).transpose(1, 2)  # [B, T, C]
        q, k, v = self.qkv(self.n1(t)).view(b, -1, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4).unbind(0)  # [B, h, T, hd]
        q, k = self.rot(q), self.rot(k)
        if torch.onnx.is_in_onnx_export():
            # Plain ops for the exported graph (TensorRT fuses them).
            y = torch.softmax(q @ k.transpose(-1, -2) * self.hd ** -0.5, -1) @ v
        else:
            # Fused attention in training: the 49 x 49 maps are not kept for backward (2026-10-28: OOM at step 0).
            y = F.scaled_dot_product_attention(q, k, v)
        t = t + self.o(y.transpose(1, 2).reshape(b, -1, c))
        g, u = self.up(self.n2(t)).chunk(2, -1)
        t = t + self.down(F.silu(g) * u)
        return t.transpose(1, 2).reshape(b, c, hh, ww)


class ValueHead(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, 8, 1, bias=False)
        self.bn = norm2d(8)
        self.fc1 = nn.Linear(8 * CELLS, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, h):
        y = F.relu(self.bn(self.conv(h))).flatten(1)
        return self.fc2(F.relu(self.fc1(y))).squeeze(1)


class ResNet(nn.Module):
    """Conv trunk over feature planes + broadcast scalar planes (16 or 22 scalars)."""

    def __init__(self, ch, blocks, n_scalars=N_SCALARS):
        super().__init__()
        self.n_scalars = int(n_scalars)
        assert self.n_scalars in VALID_N_SCALARS, self.n_scalars
        self.stem = nn.Sequential(nn.Conv2d(SPARSE_PLANES + self.n_scalars, ch, 3, padding=1, bias=False), norm2d(ch), nn.ReLU())
        self.blocks = init_trunk(nn.Sequential(*[ResBlock(ch) for _ in range(blocks)]), ch)
        self.head = ValueHead(ch)

    def forward(self, x):
        b = x.shape[0]
        planes = x[:, :SPARSE_DIM].reshape(b, SPARSE_PLANES, N, N)
        sc = x[:, SPARSE_DIM : SPARSE_DIM + self.n_scalars].reshape(b, self.n_scalars, 1, 1).expand(b, self.n_scalars, N, N)
        h = self.blocks(self.stem(torch.cat([planes, sc], 1)))
        return self.head(h)


class FcResNet(nn.Module):
    """A fully connected first layer dense_dim -> CELLS*ch (the NNUE-style accumulator,
    reshaped onto the board), then a conv ResNet."""

    def __init__(self, ch, blocks, n_scalars=N_SCALARS):
        super().__init__()
        self.n_scalars = int(n_scalars)
        assert self.n_scalars in VALID_N_SCALARS, self.n_scalars
        self.ch = ch
        self.fc = nn.Linear(SPARSE_DIM + self.n_scalars, CELLS * ch)
        self.bn = norm2d(ch)
        self.blocks = init_trunk(nn.Sequential(*[ResBlock(ch) for _ in range(blocks)]), ch)
        self.head = ValueHead(ch)

    def forward(self, x):
        b = x.shape[0]
        h = F.relu(self.bn(self.fc(x).reshape(b, self.ch, N, N)))
        return self.head(self.blocks(h))


class Mlp(nn.Module):
    """NNUE-shaped: the first layer is a (sparse-input) accumulator, clipped."""

    def __init__(self, widths, n_scalars=N_SCALARS):
        super().__init__()
        self.n_scalars = int(n_scalars)
        assert self.n_scalars in VALID_N_SCALARS, self.n_scalars
        dims = [SPARSE_DIM + self.n_scalars] + widths
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(dims[-1], 1)

    def forward(self, x):
        for l in self.layers:
            x = torch.clamp(l(x), 0.0, 1.0)
        return self.out(x).squeeze(1)


def build(arch, n_scalars=N_SCALARS):
    kind, spec = arch.split(":")
    if kind == "mlp":
        return Mlp([int(w) for w in spec.split(",")], n_scalars=n_scalars)
    ch, blocks = (int(v) for v in spec.split("x"))
    if kind == "res":
        return ResNet(ch, blocks, n_scalars=n_scalars)
    if kind == "fcres":
        return FcResNet(ch, blocks, n_scalars=n_scalars)
    raise ValueError(arch)


class Export(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


class SparseExport(nn.Module):
    """Same net, sparse inputs: `idx` [B, MAX_ACTIVE] int32 active features
    (unused slots = SPARSE_DIM, a spare column dropped after the scatter) and
    `scal` [B, n_scalars] f32. ~9x fewer bytes per row to the GPU than `x`."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, idx, scal):
        b = idx.shape[0]
        ones = torch.ones(b, MAX_ACTIVE, device=scal.device, dtype=scal.dtype)
        x = torch.zeros(b, SPARSE_DIM + 1, device=scal.device, dtype=scal.dtype)
        x = x.scatter(1, idx.long(), ones)[:, :SPARSE_DIM]
        return torch.sigmoid(self.net(torch.cat([x, scal], 1)))


def export_onnx(net, out, dev, n_scalars=None):
    """`value.onnx` (dense input `x`) and `value_sparse.onnx` (`idx`, `scal`)."""
    net.eval()
    ns = int(getattr(net, "n_scalars", N_SCALARS)) if n_scalars is None else int(n_scalars)
    assert ns in VALID_N_SCALARS, ns
    dense_dim = SPARSE_DIM + ns
    torch.onnx.export(
        Export(net).to(dev).eval(),
        torch.zeros(64, dense_dim, device=dev),
        os.path.join(out, "value.onnx"),
        input_names=["x"],
        output_names=["v"],
        dynamic_axes={"x": {0: "b"}, "v": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        SparseExport(net).to(dev).eval(),
        (
            torch.full((64, MAX_ACTIVE), SPARSE_DIM, dtype=torch.int32, device=dev),
            torch.zeros(64, ns, device=dev),
        ),
        os.path.join(out, "value_sparse.onnx"),
        input_names=["idx", "scal"],
        output_names=["v"],
        dynamic_axes={"idx": {0: "b"}, "scal": {0: "b"}, "v": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )


def outcome_value(recs):
    """(z, known): the mover's game result as 0 / 0.5 / 1, and whether known."""
    code = recs["outcome"] & 3
    z = np.where(code == 3, 1.0, np.where(code == 2, 0.5, 0.0)).astype(np.float32)
    return z, code != 0


def load_compatible(net, path, dev):
    """Load weights saved under an older input layout (fewer sparse planes
    and/or legacy 16-scalar layout): input weights for planes and scalars both
    layouts have are copied to their new positions; weights for new planes or
    new multi-point scalars start at zero, so the loaded net computes exactly
    what the old one did."""
    old = torch.load(path, map_location=dev)
    cur = net.state_dict()
    net_ns = int(getattr(net, "n_scalars", N_SCALARS))
    for k, w in old.items():
        if k not in cur or cur[k].shape == w.shape:
            continue
        new = torch.zeros_like(cur[k])
        if w.dim() == 4:  # conv stem: [out, planes + scalars, kh, kw]
            if net_ns == N_SCALARS and w.shape[1] == SPARSE_PLANES + N_SCALARS_S16:
                new[:, : w.shape[1]] = w
            elif net_ns == N_SCALARS and (w.shape[1] - N_SCALARS_S16) in (17, 25):
                p_old = w.shape[1] - N_SCALARS_S16
                new[:, :p_old] = w[:, :p_old]
                new[:, SPARSE_PLANES : SPARSE_PLANES + N_SCALARS_S16] = w[:, p_old:]
            else:
                p_old = w.shape[1] - net_ns
                assert 0 <= p_old <= SPARSE_PLANES, (k, w.shape, cur[k].shape, net_ns)
                new[:, :p_old] = w[:, :p_old]
                new[:, SPARSE_PLANES : SPARSE_PLANES + net_ns] = w[:, p_old:]
        elif w.dim() == 2:  # dense first layer: [out, planes * CELLS + scalars]
            if net_ns == N_SCALARS and (w.shape[1] - N_SCALARS_S16) % CELLS == 0 and (w.shape[1] - N_SCALARS) % CELLS != 0:
                old_ns = N_SCALARS_S16
            else:
                old_ns = net_ns
            s_old = w.shape[1] - old_ns
            assert 0 <= s_old <= SPARSE_DIM, (k, w.shape, cur[k].shape, net_ns)
            new[:, :s_old] = w[:, :s_old]
            new[:, SPARSE_DIM : SPARSE_DIM + old_ns] = w[:, s_old:]
        else:
            raise ValueError(f"cannot adapt {k}: {tuple(w.shape)} -> {tuple(cur[k].shape)}")
        print(f"adapted {k}: {tuple(w.shape)} -> {tuple(new.shape)} (new inputs zero)")
        old[k] = new
    net.load_state_dict(old)


def evaluate(net, x, y, dev, bs=8192, z=None):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xb = x.dense(torch.arange(i, min(i + bs, len(x)), device=dev))
            out.append(torch.sigmoid(net(xb)).float().cpu().numpy())
    net.train()
    p = np.concatenate(out)
    err = p - y
    extra = {}
    if z is not None and z[1].any():
        # How well the values predict the games' actual results.
        zz, known = z
        extra["outcome_mse"] = float(np.mean((p[known] - zz[known]) ** 2))
    return extra | {
        "mse": float(np.mean(err**2)),
        "mae": float(np.mean(np.abs(err))),
        "r": float(np.corrcoef(p, y)[0, 1]) if len(y) > 2 else float("nan"),
        # BCE against the soft targets, minus its floor (the targets' own entropy).
        "bce_excess": float(
            np.mean(-(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))))
            - np.mean(-(y * np.log(np.clip(y, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - y, 1e-6, 1))))
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+")
    ap.add_argument("--export-only", action="store_true", help="just export --init's weights (ONNX graphs) into --out")
    ap.add_argument("--arch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="checkpoint (.pt) to start from")
    ap.add_argument("--epochs", type=float, default=6.0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--min-visits", type=int, default=0, help="train only on records with at least this many descents (the holdout keeps all)")
    ap.add_argument("--outcome-weight", type=float, default=0.0, help="train on (1-w)*search value + w*game result where the result is known")
    ap.add_argument("--outcome-decay", type=float, default=1.0, help="scale the outcome weight by this per turn to the game's end")
    ap.add_argument("--ema", type=float, default=0.0, help="evaluate and export an exponential moving average of the weights with this decay (0 = off)")
    ap.add_argument("--keep-best", type=int, default=1, help="export the checkpoint with the best holdout MSE seen at the log points, not the last")
    ap.add_argument("--n-scalars", type=int, choices=VALID_N_SCALARS, default=None, help="scalar count (16 legacy or 22 multi-point; default: infer from --init, else 22)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    n_scalars = args.n_scalars
    if n_scalars is None:
        if args.init:
            meta_p = os.path.join(os.path.dirname(args.init), "meta.json")
            if os.path.exists(meta_p):
                with open(meta_p) as f:
                    n_scalars = int(json.load(f).get("n_scalars", N_SCALARS_S16))
            else:
                n_scalars = N_SCALARS_S16
        else:
            n_scalars = N_SCALARS

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    if args.export_only:
        net = build(args.arch, n_scalars=n_scalars).to(dev)
        load_compatible(net, args.init, dev)
        os.makedirs(args.out, exist_ok=True)
        export_onnx(net, args.out, dev, n_scalars=n_scalars)
        print(f"exported {args.init} to {args.out}")
        return
    t0 = time.time()
    every = max(2, int(round(1 / args.holdout))) if args.holdout > 0 else 0
    train, hold, nfiles = load_chunks(args.data, args.max_records or None, every, n_scalars=n_scalars)
    if len(hold) == 0:  # too few files: fall back to a random split
        perm = rng.permutation(len(train))
        n_hold = max(1, int(len(train) * args.holdout))
        hold, train = train[perm[:n_hold]], train[perm[n_hold:]]
    if args.min_visits:
        train = train[train["visits"] >= args.min_visits]
    recs = train
    x_tr, y_tr = SparseSet(train, dev), train["target"].astype(np.float32)
    x_ho, y_ho = SparseSet(hold, dev), hold["target"].astype(np.float32)
    z_ho = outcome_value(hold)
    z_tr, known_tr = outcome_value(train)
    print(f"game results known for {known_tr.mean():.3f} of training records")
    if args.outcome_weight > 0:
        # Train and judge (holdout, keep-best) on the same mixed target.
        def mix(recs, y, z, known):
            w = args.outcome_weight * args.outcome_decay ** (recs["outcome"] >> 2).astype(np.float32) * known
            return ((1 - w) * y + w * z).astype(np.float32)

        y_tr = mix(train, y_tr, z_tr, known_tr)
        y_ho = mix(hold, y_ho, *z_ho)
    print(f"loaded {len(train) + len(hold)} records from {nfiles} chunks in {time.time() - t0:.1f}s; train {len(train)} holdout {len(hold)} (whole files)")
    print(f"target mean {y_tr.mean():.3f} std {y_tr.std():.3f}; stage mix {np.bincount(train['stage'], minlength=4).tolist()}")

    net = build(args.arch, n_scalars=n_scalars).to(dev)
    if args.init:
        load_compatible(net, args.init, dev)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"arch {args.arch}: {n_params} params")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = int(math.ceil(args.epochs * len(train) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)

    base = evaluate(net, x_ho, y_ho, dev, z=z_ho)
    # The static evaluation stored with each record: how far the search moved it.
    prior_err = hold["prior"] - y_ho
    print(f"holdout before: {base} | prior-vs-target mse {np.mean(prior_err**2):.4f} mae {np.mean(np.abs(prior_err)):.4f}")

    y_gpu = torch.from_numpy(y_tr).to(dev)
    t0 = time.time()
    log_every = max(1, steps // 20)
    best = (base["mse"], {k: v.clone() for k, v in net.state_dict().items()}, 0)
    # EMA of parameters and BN buffers; `judged` is what gets evaluated/kept.
    ema = copy.deepcopy(net) if args.ema > 0 else None
    judged = ema if ema is not None else net
    if ema is not None:
        # The state dicts alias the live tensors (all updates are in place),
        # so they are collected once; floats blend in two fused launches.
        e_sd, n_sd = ema.state_dict(), net.state_dict()
        fl = [k for k in e_sd if e_sd[k].dtype.is_floating_point]
        ema_f, net_f = [e_sd[k] for k in fl], [n_sd[k] for k in fl]
        ema_i = [(e_sd[k], n_sd[k]) for k in e_sd if not e_sd[k].dtype.is_floating_point]
    for step in range(steps):
        idx = torch.randint(0, len(train), (args.batch,), device=dev)
        xb = x_tr.dense(idx)
        yb = y_gpu[idx]
        loss = F.binary_cross_entropy_with_logits(net(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_mul_(ema_f, args.ema)
                torch._foreach_add_(ema_f, net_f, alpha=1 - args.ema)
                for pe, pn in ema_i:
                    pe.copy_(pn)
        if (step + 1) % log_every == 0 or step + 1 == steps:
            m = evaluate(judged, x_ho, y_ho, dev, z=z_ho)
            print(f"step {step + 1}/{steps} loss {loss.item():.4f} holdout mse {m['mse']:.5f} mae {m['mae']:.4f} r {m['r']:.4f} bce+ {m['bce_excess']:.5f} z-mse {m.get('outcome_mse', float('nan')):.4f} ({time.time() - t0:.0f}s)", flush=True)
            if m["mse"] < best[0]:
                best = (m["mse"], {k: v.clone() for k, v in judged.state_dict().items()}, step + 1)

    if ema is not None:
        net.load_state_dict(ema.state_dict())
    if args.keep_best:
        net.load_state_dict(best[1])
        print(f"keeping step {best[2]} (holdout mse {best[0]:.5f})")
    final = evaluate(net, x_ho, y_ho, dev, z=z_ho)
    torch.save(net.state_dict(), os.path.join(args.out, "net.pt"))
    export_onnx(net, args.out, dev, n_scalars=n_scalars)
    if isinstance(net, Mlp):
        # Raw weights for the Rust CPU evaluator (bfs::CpuMlpEval): u32 layer
        # count, u32 dims (in, h1, ..., 1), then per layer W as [in][out] f32
        # (transposed, so a sparse input adds one contiguous row) and b [out].
        layers = list(net.layers) + [net.out]
        with open(os.path.join(args.out, "mlp.bin"), "wb") as f:
            f.write(np.array([len(layers)], "<u4").tobytes())
            f.write(np.array([SPARSE_DIM + n_scalars] + [l.out_features for l in layers], "<u4").tobytes())
            for l in layers:
                f.write(l.weight.detach().float().cpu().numpy().T.astype("<f4").tobytes())
                f.write(l.bias.detach().float().cpu().numpy().astype("<f4").tobytes())
    meta = {
        "arch": args.arch,
        "params": n_params,
        "data": args.data,
        "records": int(len(recs)),
        "epochs": args.epochs,
        "sparse_planes": SPARSE_PLANES,
        "n_scalars": n_scalars,
        "holdout": final,
        "holdout_before": base,
        "prior_mse": float(np.mean(prior_err**2)),
        "train_seconds": time.time() - t0,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("final", json.dumps(meta))


if __name__ == "__main__":
    main()
