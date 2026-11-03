#!/bin/bash
# End-to-end (real TRT evaluator, 600 positions x 800 visits) for the narrow NNUE (2026-11-03): m6e512 vs m6e at the
# full-quality legality (fc=1, exact resolve), 20 threads.
cd /home/matir/playground
while pgrep -x night63.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; T=$O/ceil_bench.test
for net in m6e512 m6e; do
  r=$(LATTICE_CUDA_GRAPH=1 CEIL_ONNX=$G CHEAP_NET=$O/$net/n8.bin CEIL_POS=$O/game_pool3.bin CEIL_THREADS=20 CEIL_N=600 \
    CEIL_OPTS="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,fc=1" timeout 900 $T --ignored --nocapture t1_cpu_ceiling 2>&1)
  echo "$(date +%H:%M) tput5 $net fc1 (600 pos, GPU): $(echo "$r" | grep 't1 ceiling' | sed 's/.*opts [^:]*: //' | cut -c1-150) | $(echo "$r" | grep '^runner:' | cut -c1-70)" >> $R
done
echo "$(date +%H:%M) tput5 done" >> $R
