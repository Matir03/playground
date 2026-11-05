#!/bin/bash
# sgq119 (user: optimal single-game config, e.g. one bot vs a human): single-game first-4-turn s/turn, p16, tail 0.95, 2 pairs 1 thread
# seed 777, budgets 1600 / 3200 / 6400 x fixed in-flight 16 / 32 / 64 / 128. Then m120 (equal-time strength) runs after.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.lwc
for nv in 1600 3200 6400; do
  for inf in 16 32 64 128; do
    tag=q119_n${nv}_if$inf
    P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95:vprior=100:$G"
    STEPS_SLOW_DUMP=$O/hang112/slow119:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 1800 $BIN steps-match --a "$P" --b "$P" --n1 $nv --pairs 2 --threads 1 \
      --seed 777 --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
    echo "$(date +%H:%M) sgq119 single game p16 tail.95 visits $nv in flight $inf: first-4-turn $(python3 $S/nnue/early_spt.py 4 $O/$tag.jsonl | grep -o '[0-9.]* s/turn over [0-9]*')" >> $R
  done
done
echo "$(date +%H:%M) sgq119 done" >> $R
