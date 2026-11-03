#!/bin/bash
# Does doubling visits pay again with p=16? (2026-11-03: with max, 3200 vs 1600 was ~+0.01 via the 800 yardstick;
# p=16 vs max h2h 0.531 at 1600, 0.604 at 3200, 0.672 at 6400.) p=16 at 3200 vs max at 1600; p=16 at 6400 vs p=16 at
# 3200. 3 seeds, s/turn.
cd /home/matir/playground
while pgrep -x night56.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.5+rl=2:vprior=100:$G"
run() { name=$1; a=$2; b=$3; na=$4; nb=$5; sd=$6; tag=g60_${name}_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$a" --b "$b" --n1 $na --n1-b $nb --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night57 $name seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R; }
for sd in 9601 10011 10021; do run p16_3200_vs_max_1600 "$P" "$Q" 3200 1600 $sd; done
for sd in 9601 10011 10021; do run p16_6400_vs_p16_3200 "$P" "$P" 6400 3200 $sd; done
echo "$(date +%H:%M) night57 done" >> $R
