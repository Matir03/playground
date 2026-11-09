#!/bin/bash
# ap190 (2026-11-09): run-level replication. ap187-189 pool 2 gave 0.831 / 0.819 / 1.124 (paired in-run SE ~10% but runs
# differ by 30%: something fixed per process run -- P/E core placement?). 8 short runs (1 pair) each of pool 1 and pool 2,
# interleaved, new seed each run; judge by the spread of per-run paired ratios.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.wk2
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95+wake=1"
export LATTICE_EVICT=1 LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1 LATTICE_CB_ALT=1
for r in 1 2 3 4 5 6 7 8; do
  for w in 1 2; do
    P="${base}+cb=16+ap=$w:vprior=100:$G"; tag=ap190_w${w}_r$r
    timeout 1200 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 --pairs 1 --threads 1 --seed $((5000 + r)) --lattice-inflight 64 --lattice-inflight-b 64 \
      --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
    p=$(python3 $(dirname $0)/arms.py $O/$tag.jsonl | grep paired)
    echo "$(date +%H:%M) ap190 pool $w run $r: $p | $(grep -a -c -i panick $O/$tag.log) panics" >> $R
  done
done
