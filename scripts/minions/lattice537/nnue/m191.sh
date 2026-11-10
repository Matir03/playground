#!/bin/bash
# m191 (2026-11-10): strength of the UI's new search settings at equal visits -- t1x cb=16+ap=1+wake=1 (continuous batching,
# prepares on a pool worker, wake-ups; ~8% faster per single-game search, ap190) vs plain, 3200 visits, 64 in flight, 64 games.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.wk2
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
export LATTICE_EVICT=1 LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1
nvidia-smi.exe --query-gpu=pstate,clocks.sm,clocks.mem --format=csv,noheader > $O/m191.clk 2>&1
python3 $S/chunked_match.py $BIN steps-match --a "${base}+cb=16+ap=1+wake=1:vprior=100:$G" --b "$base:vprior=100:$G" \
  --n1 3200 --n1-b 3200 --pairs 32 --threads 16 --seed 9611 --lattice-inflight 64 --lattice-inflight-b 64 \
  --openings $D/openings_even256.bin --even-bid --game-log $O/m191.jsonl > $O/m191.log 2>&1
echo "$(date +%H:%M) m191 UI settings (cb16+ap1+wake) vs plain, 3200 visits, 64 in flight: $(grep '^A score' $O/m191.log || tail -2 $O/m191.log) | $(grep -a -c -i panick $O/m191.log) panics" >> $R
