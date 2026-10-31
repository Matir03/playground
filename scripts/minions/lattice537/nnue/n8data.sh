#!/bin/bash
# nnue8 training rows (2026-10-30): the teacher-guided PUCT walk (gen1356's tier-2 node values, tier-1 values of complete
# turns, illegal = 0) dumping every child it values. CPU ORT. Deep positions 60..299 (0..59 are the quality test) and
# 600 opening-pool positions.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; BIN=$O/minions-engine
nice -n 12 $BIN rw-value --positions $D/deep/positions.bin --net $D/nets/gen1356 --first 60 --count 240 --k 128 --secs 90 --threads 4 \
  --guide-tau 0.03 --guide-c 1.0 --seed 11 --dump $O/rows_deep.bin > $O/rows_deep.jsonl 2> $O/rows_deep.err &
nice -n 12 $BIN rw-value --positions $D/openings.bin --net $D/nets/gen1356 --first 0 --count 600 --k 128 --secs 90 --threads 4 \
  --guide-tau 0.03 --guide-c 1.0 --seed 12 --dump $O/rows_open.bin > $O/rows_open.jsonl 2> $O/rows_open.err &
wait
echo done > $O/data.done
