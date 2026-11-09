#!/bin/bash
# ap187 (2026-11-09): continuous batching + pool prepares + wakeups (cb=16+ap=W+wake=1, root lattice fixed) PAIRED with plain
# (+wake) in one game, W = 2 / 4 / 8: does a smaller pool slow the main thread less (hybrid P/E cores, hyperthreads)?
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.wk2
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95+wake=1"
export LATTICE_EVICT=1 LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1 LATTICE_CB_ALT=1
for w in 2 4 8; do
  P="${base}+cb=16+ap=$w:vprior=100:$G"; tag=ap187_w$w
  timeout 2400 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 --pairs 2 --threads 1 --seed 4821 --lattice-inflight 64 --lattice-inflight-b 64 \
    --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  r=$(python3 scripts/minions/lattice537/nnue/arms.py $O/$tag.jsonl | tr '\n' '|' | sed -e 's/prep_jobs=0 prep_main_secs=0.000 prep_pool_secs=0.000 //')
  echo "$(date +%H:%M) ap187 pool $w: $r $(grep -a -c -i panick $O/$tag.log) panics" >> $R
done
