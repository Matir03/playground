#!/bin/bash
# rep131: replicate the claim behind the UI config (p16 3200: 64 / 128 in flight + tail .95 cost nothing vs 16) on a fresh seed (4801), 32 pairs.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$D/bin/minions-engine.ui
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"; A="$base+tail=0.95:vprior=100:$G"
for inf in 64 128; do
  tag=r131_if$inf
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 3200 --n1-b 3200 \
    --pairs 32 --threads 16 --seed 4801 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) rep131 A $inf in flight + tail vs B 16 (p16 3200, seed 4801): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) rep131 done" >> $R
