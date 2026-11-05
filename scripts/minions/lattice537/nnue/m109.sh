#!/bin/bash
# m109 (user: p=16 scales with visits; max does not): adaptive in-flight with the p=16 backup. Seed 9601, 32 pairs, B = fixed 16, p16, 3200.
#  a) A ramped (ifr 12, max 256), p16, 3200 visits (equal visits: does ramping keep quality under p16?)
#  b) A ramped, p16, 6400 visits (equal single-game time)
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.ifr
B="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
A="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+ifr=12:vprior=100:$G"
for cfg in "a 3200" "b 6400"; do
  set -- $cfg; arm=$1; na=$2; tag=m109$arm
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 $na --n1-b 3200 \
    --pairs 32 --threads 16 --seed 9601 --lattice-inflight 256 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m109$arm (p16: A ramped ifr 12 max 256 at $na visits vs B fixed 16 at 3200): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) m109 done" >> $R
