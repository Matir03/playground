#!/bin/bash
# Ceiling of the fixed-order guided walk (2026-10-30, user's cheap-NNUE tier 2): gen1356's own tier-2 node value of each
# option's child as the guide (a perfect NNUE), CPU ORT; 60 run32k positions, up to 512 distinct turns each, valued by
# tier 1 -> rw_quality.py vs tier 2's first k turns. tau 0 (best-first), 0.03, 0.1.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537
for t in 0 0.03 0.1; do
  [ -s $D/rw/guided_$t.jsonl ] || nice -n 15 $D/rw/minions-engine rw-value --positions $D/deep/positions.bin --net $D/nets/gen1356 --count 60 --k 512 --secs 120 --threads 4 --guide-tau $t > $D/rw/guided_$t.jsonl 2> $D/rw/guided_$t.err
  python/.venv/bin/python scripts/minions/lattice537/rw_quality.py $D/rw/guided_$t.jsonl $D/deep/run32k/trees > $D/rw/guided_$t.quality 2>&1
done
echo done > $D/rw/guided.done
