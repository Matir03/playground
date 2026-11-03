#!/bin/bash
# bp=8 at 1600, two more seeds (2026-11-02): 3 seeds gave 0.508 vs max 0.573 (opposite of 3200). Seeds 10031/10041 (max at
# 1600 there: 0.523 / 0.609) -> 5 seeds at both 1600 and 3200.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
P8="pw=16/0.5:quickp:t1x=bp=8+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night49.sh > /dev/null; do sleep 30; done
for sd in 10031 10041; do
  tag=g53_bp8_1600_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$P8" --b "$Q" --n1 1600 --n1-b 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night50 prod 1600 bp=8 vs prod 800 max seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) night50 done" >> $R
