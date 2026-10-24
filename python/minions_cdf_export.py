"""Export a lattice net's --cdf head (cdf.pt) as cdf.bin for the Rust search (crates/games/minions/src/cdf.rs).

  minions_cdf_export.py NETDIR   -> NETDIR/cdf.bin

Little-endian: b"CDFHEAD1", u32 C (trunk channels), u32 cells (49), u32 hidden (128), u32 bins (64),
then f32 conv weight [8, C], conv bias [8], fc1 weight [hidden, 8*cells], fc1 bias [hidden],
fc2 weight [bins, hidden], fc2 bias [bins] (row-major, PyTorch order: fc1 input index = ch*cells + cell)."""
import struct, sys, os
import numpy as np
import torch

d = sys.argv[1]
sd = torch.load(os.path.join(d, "cdf.pt"), map_location="cpu")
cw = sd["conv.weight"].numpy()[:, :, 0, 0].astype("<f4")
c = cw.shape[1]
f1 = sd["fc1.weight"].numpy().astype("<f4")
f2 = sd["fc2.weight"].numpy().astype("<f4")
cells = f1.shape[1] // cw.shape[0]
with open(os.path.join(d, "cdf.bin"), "wb") as f:
    f.write(b"CDFHEAD1" + struct.pack("<4I", c, cells, f1.shape[0], f2.shape[0]))
    for a in (cw, sd["conv.bias"].numpy(), f1, sd["fc1.bias"].numpy(), f2, sd["fc2.bias"].numpy()):
        f.write(np.ascontiguousarray(a, dtype="<f4").tobytes())
print(f"{d}/cdf.bin: C {c}, cells {cells}, hidden {f1.shape[0]}, bins {f2.shape[0]}")
