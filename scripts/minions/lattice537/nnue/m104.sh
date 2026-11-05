#!/bin/bash
# m104: does the in-flight penalty shrink with budget (single-game play at human-vs-engine budgets)? Equal visits 3200 vs 3200,
# B = production (in flight 16), seed 9601, 32 pairs: a) A in flight 64, b) A in flight 256. At 800 visits 64 scored 0.250.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$D/bin/minions-engine.cycle
P="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for cfg in "a 64" "b 256"; do
  set -- $cfg; arm=$1; inf=$2; tag=m104$arm
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 \
    --pairs 32 --threads 16 --seed 9601 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m104$arm (A in flight $inf vs B 16, both 3200 visits): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) m104 done" >> $R
