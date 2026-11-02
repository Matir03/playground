#!/bin/bash
# Runner phase profile (2026-11-01 evening): production self-match, 22 games, in-flight 64 / 256, 1 session, with
# graph replay phases (copy-in+sync, replay, copy-out+sync per tier) from minions-engine.prof.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; BIN=$O/minions-engine.prof; R=$O/results.txt
PROD="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for inf in 64 256; do
  log=$O/satcap4_p$inf.log
  LATTICE_CUDA_GRAPH=1 LATTICE_MIN_ROWS=512 timeout 900 $BIN steps-match --a "$PROD" --b "$PROD" --n1 800 --pairs 11 --threads 22 --seed 9601 \
    --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid > $log 2>&1
  echo "$(date +%H:%M) satcap4 p$inf: $(grep '^runner:' $log | sed 's/; calls tier-1.*//' | cut -c1-600)" >> $R
done
echo "$(date +%H:%M) satcap4 done" >> $R
