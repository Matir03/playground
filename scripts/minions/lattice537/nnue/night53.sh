#!/bin/bash
# Does p=8 keep gaining with depth? (2026-11-03: h2h vs max -0.026 at 1600, +0.047 at 3200.) Head-to-head at 6400, 3 seeds.
cd /home/matir/playground
while pgrep -x night52.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
P="pw=16/0.5:quickp:t1x=bp=8+rp=0.5+rl=2:vprior=100:$G"
for nv in 6400; do
  for sd in 9601 10011 10021; do
    tag=g56_h2h_bp8_${nv}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$Q" --n1 $nv --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night53 bp=8 vs max head-to-head at $nv seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
  done
done
echo "$(date +%H:%M) night53 done" >> $R
