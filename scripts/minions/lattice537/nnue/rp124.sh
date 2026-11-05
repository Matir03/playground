#!/bin/bash
# rp124: root-parallel single-game search (t1x rpar=K; K threads of n1/K visits each, merged at the root), CUDA graphs on, p16 tail .95.
#  speed: 1 pair 1 thread seed 777, 3200 visits: rpar 1/2/4/8 at in flight 16, rpar 4 at in flight 64
#  strength (equal visits 3200, seed 9601, 32 pairs, chunked = graphs): rpar 2 / rpar 4 (in flight 16) vs rpar 1 (in flight 16)
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.rpar
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
for cfg in "1 16" "2 16" "4 16" "8 16" "4 64"; do
  set -- $cfg; k=$1; inf=$2; tag=r124_k${k}_if$inf
  P="$base+rpar=$k:vprior=100:$G"
  LATTICE_CUDA_GRAPH=1 STEPS_SLOW_DUMP=$O/hang112/slow124:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 1800 $BIN steps-match --a "$P" --b "$P" --n1 3200 \
    --pairs 2 --threads 1 --seed 777 --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  echo "$(date +%H:%M) rp124 single game graphs 3200 rpar $k in flight $inf: first-4-turn $(python3 $S/nnue/early_spt.py 4 $O/$tag.jsonl | grep -o '[0-9.]* s/turn over [0-9]*') | $(grep -a -c -i panick $O/$tag.log) panics" >> $R
done
B="$base:vprior=100:$G"
for k in 2 4; do
  tag=m124_k$k; A="$base+rpar=$k:vprior=100:$G"
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 3200 --n1-b 3200 \
    --pairs 32 --threads 16 --seed 9601 --lattice-inflight 16 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m124 rpar $k vs rpar 1 (p16 3200 equal visits, in flight 16): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) rp124 done" >> $R
