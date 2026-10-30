"""T / Tc / R tier-1 and tier-2 latency on TensorRT fp16 (2026-10-29: in self-play T's tier-2 calls took 0.4-2.3 s vs
R's 19 ms, while on the CPU EP T is only ~2x R). Explicit profiles like the engine's (1 .. 512 rows, 24 kids per row,
opt 128), engines cached in a scratch dir; the median of 20 runs per batch size, plus the CUDA EP for reference.
Usage: trt_bench.py <cache dir> <net dir>..."""
import os, sys, time
import numpy as np
import onnxruntime as ort
sys.path.insert(0, "python")
import minions_lattice_learner as L

cache, nets = sys.argv[1], sys.argv[2:]
KPR, MAXR, OPT = 24, 512, 128
rng = np.random.default_rng(0)


def feeds(b, c):
    ridx = np.full((b, L.MAX_ACTIVE), L.SPARSE_DIM, np.int32)
    for i in range(b):
        n = rng.integers(20, 60)
        ridx[i, :n] = rng.choice(L.SPARSE_DIM, n, replace=False)
    rscal = rng.random((b, L.N_SCALARS)).astype(np.float32)
    f1 = {"ridx": ridx, "rscal": rscal}
    f2 = {"hs": rng.standard_normal((b, c, 7, 7)).astype(np.float16), "hidx": np.arange(b, dtype=np.int32), "nidx": ridx,
          "nscal": rscal, "kid": rng.integers(0, 49 * 37, b * KPR).astype(np.int32)}
    return f1, f2


def shapes(c, b):
    return (f"ridx:{b}x{L.MAX_ACTIVE},rscal:{b}x{L.N_SCALARS}",
            f"hs:{b}x{c}x7x7,hidx:{b},nidx:{b}x{L.MAX_ACTIVE},nscal:{b}x{L.N_SCALARS},kid:{b * KPR}")


def timed(s, f, reps=20):
    s.run(None, f)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        s.run(None, f)
        ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


so = ort.SessionOptions()
so.log_severity_level = 3
for d in nets:
    name = os.path.basename(d.rstrip("/"))
    c = 96
    for ep in ("trt", "cuda"):
        sess = []
        for i, f in enumerate(("tier1.onnx", "tier2.onnx")):
            if ep == "trt":
                lo, op, hi = shapes(c, 1)[i], shapes(c, OPT)[i], shapes(c, MAXR)[i]
                cd = os.path.join(cache, f"{name}_{f}")
                os.makedirs(cd, exist_ok=True)
                prov = [("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": cd,
                                                       "trt_profile_min_shapes": lo, "trt_profile_opt_shapes": op, "trt_profile_max_shapes": hi}),
                        "CUDAExecutionProvider"]
            else:
                prov = ["CUDAExecutionProvider"]
            t0 = time.time()
            sess.append(ort.InferenceSession(os.path.join(d, f), so, providers=prov))
            print(f"{name} {ep} {f}: session {time.time() - t0:.0f}s", flush=True)
        for b in (16, 64, 256):
            f1, f2 = feeds(b, c)
            print(f"{name:3s} {ep:4s} b={b:3d}: tier1 {timed(sess[0], f1):8.2f} ms  tier2 {timed(sess[1], f2):8.2f} ms", flush=True)
