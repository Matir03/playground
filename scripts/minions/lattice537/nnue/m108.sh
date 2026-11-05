#!/bin/bash
# m108: control for m107: what are 2x visits worth with fixed in-flight 16? A 6400 vs B 3200, and A 1600 vs B 800. Seed 9601, 32 pairs.
cd /home/matir/playground
while pgrep -x m107.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.ifr
P="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for cfg in "a 6400 3200" "b 1600 800"; do
  set -- $cfg; arm=$1; na=$2; nb=$3; tag=m108$arm
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$P" --n1 $na --n1-b $nb \
    --pairs 32 --threads 16 --seed 9601 --lattice-inflight 16 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m108$arm (fixed 16: A $na visits vs B $nb): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) m108 done" >> $R
