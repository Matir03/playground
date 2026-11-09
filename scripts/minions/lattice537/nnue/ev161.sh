#!/bin/bash
# ev161 (2026-11-09): is the search unchanged with lattice state eviction? One serial single game (800 visits, 16 in flight,
# fixed seed) with LATTICE_EVICT 0, 0 again (is it deterministic at all?), 1 and 2; compare the game logs.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.evict
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
export LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1
for arm in 0 0b 1 2; do
  LATTICE_EVICT=${arm%b} timeout 1200 $BIN steps-match --a "$P" --b "$P" --n1 800 --n1-b 800 --pairs 1 --threads 1 --seed 4801 --lattice-inflight 16 \
    --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid --game-log $O/ev161_$arm.jsonl > $O/ev161_$arm.log 2>&1
  echo "$(date +%H:%M) ev161 evict $arm: exit $? $(grep '^A score' $O/ev161_$arm.log | grep -o 'in [0-9]*s') | $(grep -a -c -i panick $O/ev161_$arm.log) panics | log md5 $(md5sum < $O/ev161_$arm.jsonl | cut -c1-8)" >> $R
done
