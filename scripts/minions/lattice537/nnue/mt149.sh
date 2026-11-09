#!/bin/bash
# mt149 (2026-11-08): t1x async=1 (evaluator batch submitted without waiting, fed next pass: GPU overlaps lattice work).
# (a) TRUE single game (serial) 3200/64+tail, async vs sync baseline mt148_if64 (1.85 s/search, same seed 4801).
# (b) strength at equal visits: async vs sync, 64+tail p16 3200, seed 4801, 32 pairs (16 games at once).
cd /home/matir/playground
while pgrep -x mt148.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.async
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
A="$base+async=1:vprior=100:$G"; B="$base:vprior=100:$G"
export LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1
tag=mt149a
[ -f $O/$tag.done ] || { STEPS_PAIR_SERIAL=1 timeout 2400 $BIN steps-match --a "$A" --b "$A" --n1 3200 --n1-b 3200 --pairs 1 --threads 1 --seed 4801 \
  --lattice-inflight 64 --lattice-inflight-b 64 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
echo "$(date +%H:%M) mt149a serial single game 3200/64 ASYNC (sync mt148_if64: 1.85 s/search): $(grep '^A score' $O/$tag.log | grep -o 'in [0-9]*s') | $(python3 $S/nnue/profsplit.py $O/$tag.jsonl | head -1)" >> $R
tag=mt149b
[ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 3200 --n1-b 3200 --pairs 32 --threads 16 --seed 4801 \
  --lattice-inflight 64 --lattice-inflight-b 64 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
echo "$(date +%H:%M) mt149b async vs sync, 64+tail p16 3200 equal visits (seed 4801): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
echo "$(date +%H:%M) mt149 done" >> $R
