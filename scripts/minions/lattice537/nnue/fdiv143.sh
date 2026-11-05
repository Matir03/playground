#!/bin/bash
# fdiv143: fdiv=8 strength on more games. Equal visits p16 3200 seed 4801, 32 pairs: (a) 64+tail+fdiv vs 16, (b) 16+fdiv vs 16.
# Equal time (fdiv142: 3.9 vs 6.4 s/search -> 1.64x): (c) 64+tail+fdiv @5200 vs 16 @3200, seed 2222, 32 pairs.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.fdiv
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"
for cfg in "a 64 3200 4801 +tail=0.95+fdiv=8" "b 16 3200 4801 +fdiv=8" "c 64 5200 2222 +tail=0.95+fdiv=8"; do
  set -- $cfg; arm=$1; inf=$2; nv=$3; seed=$4; x=$5; tag=fd143$arm
  A="$base$x:vprior=100:$G"
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow143:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" \
    --n1 $nv --n1-b 3200 --pairs 32 --threads 16 --seed $seed --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) fdiv143$arm A $inf @$nv$x vs B 16 @3200 (p16, seed $seed): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | diag: $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s expand_rows %s secs %s | ", $1, $15, $39}')" >> $R
done
echo "$(date +%H:%M) fdiv143 done" >> $R
