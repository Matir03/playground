# Copy a lattice-gen t2/ dir keeping the first `frac` of each chunk's records (and their kids), headers rewritten.
import sys, glob, os, struct
import numpy as np
sys.path.insert(0, 'python')
import minions_lattice_learner as L
src, dst, frac = sys.argv[1], sys.argv[2], float(sys.argv[3])
os.makedirs(dst, exist_ok=True)
tot = 0
for p in sorted(glob.glob(os.path.join(src, 'chunk_*.bin'))):
    r = L.read_chunk(p, b"MLT2", L.T2_DTYPE)
    k = L.read_chunk(p[:-4] + ".kids", b"MLTK", L.KID_DTYPE)
    m = int(round(frac * len(r)))
    nk = int(r["kids"][:m].sum())
    for path, arr, n in ((p, r, m), (p[:-4] + ".kids", k, nk)):
        with open(path, 'rb') as f:
            h = bytearray(f.read(16))
        h[8:12] = struct.pack('<I', n)
        with open(os.path.join(dst, os.path.basename(path)), 'wb') as f:
            f.write(bytes(h))
            f.write(arr[:n].tobytes())
    tot += m
print('kept', tot)
