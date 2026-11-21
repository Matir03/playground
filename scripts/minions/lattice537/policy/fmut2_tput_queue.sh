#!/bin/bash
# 2026-11-20: Clean (zero CPU contention) GPU throughput & saturation benchmark of the
# CPU-optimized fast-mutant binary (minions-engine.fmut2, commit bde1a42: 2.72x 32k CPU
# speedup, 13.3x faster tier1.rs, 3.0x faster fast_mutant_sink).
# Queued cleanly behind fmut_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; P=$D/policy; B=$P/minions-engine.fmut2
while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/fmut_queue.sh"{f=1} END{exit !f}'; do sleep 30; done

echo "=== fmut2 clean GPU saturation sweep ($(date +%T))"
for spec in \
  "fmut2_50_i64:8:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast" \
  "fmut2_80_mc32_i64:8:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast --mutant-cap 32" \
  "fmut2_90_mc64_i64:8:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.9 --mutant-fast --mutant-cap 64" \
  "fmut2_80_mc32_i64_nofv:8:64:--mutant-p 0.8 --mutant-fast --mutant-cap 32" \
  "fmut2_90_mc64_i64_w12:12:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.9 --mutant-fast --mutant-cap 64" \
  "fmut2_90_mc64_i128:8:128:--frac-visits 2 --frac-temp 1 --mutant-p 0.9 --mutant-fast --mutant-cap 64"; do
  IFS=: read -r name w infl extra <<< "$spec"
  tag=tp_$name
  ( for i in $(seq 1 20); do sleep 15; timeout -k 5 20 nvidia-smi.exe --query-gpu=utilization.gpu,power.draw --format=csv,noheader 2>/dev/null | tail -1; done > $P/$tag.gpu ) &
  RUNS=1 SECS=300 TAG=$tag BP=16 WORKERS=$w INFL=$infl EXTRA="$extra" RBIN=$B \
    bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_$tag.log 2>&1
  wait
  n=$(wc -l < $P/repeat_deep_$tag/run1/first_turns.jsonl 2>/dev/null || echo 0)
  gpu=$(awk -F, '/%/ {u+=$1; c++} END {if (c) printf "%.0f%%", u/c; else print "n/a"}' $P/$tag.gpu)
  tot=$(grep "self-play totals:" $P/repeat_deep_$tag/run1.log | tail -1 | sed 's/^ *//')
  run=$(grep "lattice runner" $P/repeat_deep_$tag/run1.log | tail -1 | sed 's/^ *//')
  echo "$tag: $n searches/5m (~$((n*2))/10m); gpu $gpu | $tot | $run"
done
echo "done ($(date +%T))"
