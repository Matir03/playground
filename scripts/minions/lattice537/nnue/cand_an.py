"""Candidate-generation curves from turn-compare logs with root_seq (sq=1): per position, the root turns in creation
order as (first GPU value, NNUE value), root mover's side. Prints best-of-first-k by GPU value, the GPU value of the
NNUE's favourite among the first k, and NNUE-vs-GPU calibration."""
import json, statistics as st, sys
K = [1, 4, 16, 64, 256, 1024, 2048]
for f in sys.argv[1:]:
    seqs = []
    for l in open(f):
        r = json.loads(l)
        s = (r.get("a_log") or {}).get("root_seq")
        if s:
            seqs.append([(g, n) for g, n in s if g is not None])
    if not seqs:
        print(f, "no root_seq"); continue
    out = [f"{f.split('/')[-1]}: {len(seqs)} pos, med turns {st.median(len(s) for s in seqs):.0f}"]
    for k in K:
        b = [max(g for g, _ in s[:k]) for s in seqs if len(s) >= k]
        nn = [max(s[:k], key=lambda t: t[1])[0] for s in seqs if len(s) >= k]
        if len(b) >= len(seqs) // 2:
            out.append(f"k{k} best {st.mean(b):.3f} nnue-pick {st.mean(nn):.3f} ({len(b)})")
    pairs = [t for s in seqs for t in s]
    g = [p[0] for p in pairs]; n = [p[1] for p in pairs]
    mg, mn = st.mean(g), st.mean(n)
    cov = sum((a - mg) * (b - mn) for a, b in pairs) / len(pairs)
    corr = cov / (st.pstdev(g) * st.pstdev(n))
    w = [st.correlation([t[0] for t in s], [t[1] for t in s]) for s in seqs if len(s) > 8 and st.pstdev([t[1] for t in s]) > 0 and st.pstdev([t[0] for t in s]) > 0]
    out.append(f"calib: nnue-gpu {mn - mg:+.3f}, corr all {corr:.2f}, within-position {st.mean(w):.2f}")
    print(" | ".join(out))
