#!/bin/bash
# fdiv144: should the UI use fdiv? Equal time vs the UI config: A 64+tail+fdiv=8 @4000 vs B 64+tail @3200 (rx141/fdiv142: ~5.2 vs ~4.1 s
# per 3200-visit search), p16, seeds 4801 and 7301, 32 pairs each. Both sides 64 in flight.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.fdiv
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
B="$base:vprior=100:$G"; A="$base+fdiv=8:vprior=100:$G"
for seed in 4801 7301; do
  tag=fd144_s$seed
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow144:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" \
    --n1 4000 --n1-b 3200 --pairs 32 --threads 16 --seed $seed --lattice-inflight 64 --lattice-inflight-b 64 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) fdiv144 A 64+tail+fdiv @4000 vs B 64+tail @3200 (p16, seed $seed): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | diag: $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s expand_rows %s secs %s | ", $1, $15, $39}')" >> $R
done
echo "$(date +%H:%M) fdiv144 done" >> $R
