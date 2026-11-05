#!/bin/bash
# m105: map the in-flight penalty vs visits/in-flight ratio at 25 (800/64 and 3200/256 at 12.5 scored ~0.25; 3200/64 at 50 scored 0.562): a) 128 @ 3200, b) 32 @ 800, vs B in flight 16 at equal visits.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$D/bin/minions-engine.cycle
P="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for cfg in "a 128 3200" "b 32 800"; do
  set -- $cfg; arm=$1; inf=$2; nv=$3; tag=m105$arm
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$P" --n1 $nv --n1-b $nv \
    --pairs 32 --threads 16 --seed 9601 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m105$arm (A in flight $inf vs B 16, both $nv visits): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) m105 done" >> $R
