#!/bin/bash
# Tier-1 batch-size sweep (user 2026-11-01: big fixed batches, proper TRT, GPU the limit). Per batch size b: a
# fixed-shape TRT fp16 engine with a CUDA graph and device-bound I/O (lattice_ort cuda_graph_tier1 test, gen1365),
# medians over 36 rounds of copy in / replay / copy out, plus the plain (non-graph) session. Rows/s serial =
# b / (in + replay + out); rows/s pipelined (copies and host prep overlapped by double buffering) = b / replay.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; R=$O/results.txt; T=$O/minions-tests.sweep
while pgrep -x night6.sh > /dev/null || pgrep -x night6b.sh > /dev/null || pgrep -x night6c.sh > /dev/null || pgrep -x night6d.sh > /dev/null || pgrep -x night3.sh > /dev/null; do sleep 60; done
W=$O/t1sweep; mkdir -p $W; cp $D/nets/gen1365/tier1.onnx $D/nets/gen1365/lattice.json $W/
for b in 16 32 64 128 256 512 1024 2048 4096; do
  [ -s $W/b$b.log ] || LATTICE_DIR=$W CG_ROWS=$b timeout 1800 $T cuda_graph_tier1 --ignored --nocapture --test-threads 1 > $W/b$b.log 2>&1
  l=$(grep "rows: plain" $W/b$b.log); m=$(grep "rows, cudaMemcpy" $W/b$b.log)
  python3 - "$b" "$l" "$m" >> $R <<'PY'
import re, sys
b = int(sys.argv[1]); f = lambda s: [float(x) for x in re.findall(r"([0-9.]+) ms", s)]
p = f(sys.argv[2]); c = f(sys.argv[3])
if len(p) < 4 or len(c) < 3:
    print(f"t1sweep b{b}: FAILED ({sys.argv[2][:80]})"); sys.exit()
plain, gin, grun, gout = p[:4]; cin, crun, cout = c[:3]
print(f"t1sweep b{b}: plain {plain:.3f} ms ({b/plain*1e3:.0f} rows/s) | graph in {cin:.3f} replay {crun:.3f} out {cout:.3f} ms -> "
      f"serial {b/(cin+crun+cout)*1e3:.0f} rows/s, pipelined {b/crun*1e3:.0f} rows/s ({crun/b*1e3:.2f} us/row)")
PY
done
rm -f $W/*.trt_cache
echo "$(date +%H:%M) t1sweep done" >> $R
