#!/bin/bash
# m102: strength of high in-flight for single-game play. B = production (in flight 16, 800 visits). A arms, seed 9601, 32 pairs:
#  a) 64 in flight, wc 0, 800 visits (quality cost at equal visits)
#  b) 64 in flight, wc 8, 800 visits (does speculative widening change it)
#  c) 64 in flight, wc 8, 1400 visits (~equal single-game time: sg101 first-4-turn s/turn 0.85 vs 1.48)
cd /home/matir/playground
while pgrep -x sg101.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.wc
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for cfg in "a 0 800" "b 8 800" "c 8 1400"; do
  set -- $cfg; arm=$1; wc=$2; n1=$3; tag=m102$arm
  A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1+wc=$wc:vprior=100:$G"
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 $n1 --n1-b 800 \
    --pairs 32 --threads 16 --seed 9601 --lattice-inflight 64 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m102$arm (A in flight 64 wc $wc $n1 visits vs B prod 16 / 800): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) m102 done" >> $R
