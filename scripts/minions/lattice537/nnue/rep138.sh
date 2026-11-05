#!/bin/bash
# rep138: is it tail or seed? 64 in flight @1600 p16 vs fixed 16: (a) seed 2222 WITHOUT tail (with tail 0.312), (b) seed 9601 WITH tail
# (without tail 0.500), (c) seed 2222 fixed 16 + tail vs fixed 16 (tail alone).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$D/bin/minions-engine.ui
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"
for cfg in "a 64 2222 -" "b 64 9601 +tail=0.95" "c 16 2222 +tail=0.95"; do
  set -- $cfg; arm=$1; inf=$2; seed=$3; x=$4; [ "$x" = - ] && x=""; tag=r138$arm
  A="$base$x:vprior=100:$G"
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 1600 --n1-b 1600 \
    --pairs 32 --threads 16 --seed $seed --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) rep138$arm A $inf in flight$x vs B 16 (p16 1600, seed $seed): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) rep138 done" >> $R
