#!/bin/bash
# rep137: third seed (2222) for the single-game width claims, p16 + tail .95 vs fixed 16, 32 pairs: 128 @3200 (0.500 / 0.375 so far),
# 64 @1600 (0.500 so far).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$D/bin/minions-engine.ui
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"; A="$base+tail=0.95:vprior=100:$G"
for cfg in "128 3200" "64 1600"; do
  set -- $cfg; inf=$1; nv=$2; tag=r137_if${inf}_n$nv
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 $nv --n1-b $nv \
    --pairs 32 --threads 16 --seed 2222 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) rep137 A $inf in flight + tail vs B 16 (p16 $nv, seed 2222): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) rep137 done" >> $R
