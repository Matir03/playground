#!/bin/bash
# et146: does the UI config beat 16 in flight at equal time WITH CUDA graphs? (match timings: 64+tail ~5.2-5.9 s vs 16 ~6.4-7.1 s per
# 3200-visit search -> ~1.25x). A 64+tail @4000 vs B 16 @3200, p16, seeds 4801 and 9601, 32 pairs each.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$D/bin/minions-engine.ui
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"; A="$base+tail=0.95:vprior=100:$G"
for seed in 4801 9601; do
  tag=et146_s$seed
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" \
    --n1 4000 --n1-b 3200 --pairs 32 --threads 16 --seed $seed --lattice-inflight 64 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) et146 A 64+tail @4000 vs B 16 @3200 (p16, seed $seed): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | diag: $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s secs %s | ", $1, $39}')" >> $R
done
echo "$(date +%H:%M) et146 done" >> $R
