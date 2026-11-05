#!/bin/bash
# rx141: where does the extra tier-2 work at width go -- root lattice or tier-1 children's lattices? (for the lattice-concurrency design)
# Same positions (seed 7301, 16 pairs), p16 3200: A 256 / 64 in flight vs B 16; per-search expand rows split root vs rest.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.rootx
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for inf in 256 64; do
  tag=rx141_f$inf
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 \
    --pairs 16 --threads 16 --seed 7301 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) rx141 A $inf vs B 16 (p16 3200, seed 7301): $(grep '^A score' $O/$tag.log | cut -c1-30) | $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s expand_rows %s root_expand_rows %s | ", $1, $15, $37}')" >> $R
done
echo "$(date +%H:%M) rx141 done" >> $R
