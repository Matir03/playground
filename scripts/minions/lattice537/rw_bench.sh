#!/bin/bash
# Random widening without tier 2 (user 2026-10-30): rw-bench on 200 positions, 2 s each, 16 threads, all three modes.
cd /home/matir/playground
O=data/models/minions/lattice537/rw; P=data/models/minions/lattice537/deep/positions.bin
for m in unchecked check walk; do
  $O/minions-engine rw-bench --positions $P --count 200 --threads 16 --secs 2 --mode $m > $O/$m.jsonl 2> $O/$m.err
  tail -1 $O/$m.err >> $O/results.txt
done
