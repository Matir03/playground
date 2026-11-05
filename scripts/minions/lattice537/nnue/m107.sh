#!/bin/bash
# m107: equal single-game time, the human-vs-engine case. A = adaptive in-flight (ifr 12, max 256) at 6400 visits vs B = fixed 16 at
# 3200 (sg106: 3.05 vs 6.15 s/turn at 3200 -> 2x). Seed 9601, 32 pairs. Then the same at 800-visit scale (A R12 max 64 at 1400 vs B 800).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.ifr
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1+ifr=12:vprior=100:$G"
for cfg in "a 6400 3200 256" "b 1400 800 64"; do
  set -- $cfg; arm=$1; na=$2; nb=$3; inf=$4; tag=m107$arm
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 $na --n1-b $nb \
    --pairs 32 --threads 16 --seed 9601 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m107$arm (A ifr 12 max $inf at $na visits vs B fixed 16 at $nb): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) m107 done" >> $R
