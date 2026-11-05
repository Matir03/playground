#!/bin/bash
# m116: drop end-of-search stragglers (t1x tail=f) for single-game speed. p16 3200.
#  single game (2 pairs, 1 thread, seed 777) first-4-turn s/turn: fixed 16; fixed 64; fixed 64 tail .95; ramp R25 max 256 tail .95
#  strength, equal visits vs fixed 16 (seed 9601, 32 pairs): fixed 64 tail .95; ramp R25 max 256 tail .95
cd /home/matir/playground
while pgrep -x slow115.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.tail
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
for cfg in "16 -" "64 -" "64 +tail=0.95" "256 +ifr=25+tail=0.95"; do
  set -- $cfg; inf=$1; x=$2; [ "$x" = - ] && x=""; tag=g116_if${inf}$(echo "$x" | tr -c 'a-z0-9' '_')
  P="$base$x:vprior=100:$G"
  STEPS_SLOW_DUMP=$O/hang112/slow116:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 3600 $BIN steps-match --a "$P" --b "$P" --n1 3200 --pairs 2 --threads 1 \
    --seed 777 --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  echo "$(date +%H:%M) sg116 single game p16 3200 in flight $inf$x: first-4-turn $(python3 $S/nnue/early_spt.py 4 $O/$tag.jsonl | grep -o '[0-9.]* s/turn over [0-9]*') | all turns $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | head -1)" >> $R
done
for cfg in "t64 64 +tail=0.95" "r25t 256 +ifr=25+tail=0.95"; do
  set -- $cfg; arm=$1; inf=$2; x=$3; tag=m116_$arm
  A="$base$x:vprior=100:$G"; B="$base:vprior=100:$G"
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow116:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" \
    --n1 3200 --n1-b 3200 --pairs 32 --threads 16 --seed 9601 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m116 $arm (p16 3200 equal visits, A in flight $inf$x vs fixed 16): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) m116 done" >> $R
