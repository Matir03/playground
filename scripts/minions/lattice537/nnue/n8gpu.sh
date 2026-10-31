#!/bin/bash
# nnue8 training rows on the GPU (2026-10-30, user: NNUE work first, GPU for data and training): the teacher-guided PUCT
# walk (gen1356 tier-2 node values, tier-1 values of complete turns, illegal = 0), TRT. ~20M rows (~5.5 GB; C: has ~39 GB).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; BIN=$O/minions-engine
$BIN rw-value --positions $D/openings.bin --net $D/nets/gen1356 --first 600 --count 2400 --k 48 --secs 60 --threads 16 --ep trt \
  --guide-tau 0.03 --guide-c 1.0 --seed 41 --dump $O/rows_gpu_open.bin > /dev/null 2> $O/rows_gpu_open.err
$BIN rw-value --positions $D/deep/positions.bin --net $D/nets/gen1356 --first 60 --count 240 --k 96 --secs 60 --threads 16 --ep trt \
  --guide-tau 0.03 --guide-c 1.0 --seed 42 --dump $O/rows_gpu_deep.bin > /dev/null 2> $O/rows_gpu_deep.err
echo done > $O/gpu_data.done
