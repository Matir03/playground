#!/bin/bash
# Direct head-to-head bp=8 vs max at equal visits (2026-11-02). Via the 800-max yardstick, bp=8 was +0.052 at 3200 (5/5
# seeds) but -0.065 at 1600 (3 seeds): an odd crossover. Head-to-head removes the yardstick: bp=8 vs max at 3200 and
# at 1600, 3 seeds each (both sides searched alike, so the comparison is direct).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
P8="pw=16/0.5:quickp:t1x=bp=8+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night50.sh > /dev/null; do sleep 30; done
for nv in 3200 1600; do
  for sd in 9601 10011 10021; do
    tag=g54_h2h_bp8_${nv}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$P8" --b "$Q" --n1 $nv --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night51 bp=8 vs max head-to-head at $nv seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
  done
done
echo "$(date +%H:%M) night51 done" >> $R
