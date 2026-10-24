#!/bin/bash
# Same 3 positions x 32k visits at 128 and 8 in flight (vs the 1365 speed test), trees saved without lattices.
cd /home/matir/playground
D=data/models/minions/lattice537
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
B=./target-dev/release/minions-engine
NET=$D/nets/gen1356
for F in 128 8; do
  O=$D/deep/if$F; mkdir -p $O
  /usr/bin/time -v $B lattice-pick --spec pw=16/0.5:vprior=100:$NET --positions $D/deep/positions.bin --first 0 --count 3 --threads 3 --inflight $F --checkpoints 800,3200,8000,16000,32000 --out $O/pick.jsonl --refs $O/refs.bin --save-trees $O/trees > $O/run.log 2>&1
  echo "if$F exit $? $(date +%T) $(grep -E 'Maximum resident|Elapsed' $O/run.log | tr -s ' ' | tr '\n' ' ')" >> $D/deep/inflight_cmp.status
done
