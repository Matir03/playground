#!/bin/bash
# 2026-11-20: Fast direct single-commitment mutants (--mutant-fast, --mutant-cap):
# Part 1: 7 x 5-min throughput & GPU-saturation sweep (searches, val/s, exp/s, rows/call, GPU busy).
# Part 2: Seed-702 deep verdicts comparing fmut50, fmut80, and fmut80+mc32 against p16 and old fvmut50 (4k/16k/32k judge).
# Waits cleanly for fvmut50_queue.sh before touching the GPU.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; P=$D/policy; B=$P/minions-engine.fmut; A=scripts/minions/lattice537/policy/analysis
while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/fvmut50_queue.sh"{f=1} END{exit !f}'; do sleep 30; done

echo "=== Part 1: fast-mutant throughput sweep ($(date +%T))"
for spec in \
  "fmut50_i16:8:16:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast" \
  "fmut50_i64:8:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast" \
  "fmut80_i64:8:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast" \
  "fmut80_mc32_i64:8:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast --mutant-cap 32" \
  "fmut90_mc64_i64:8:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.9 --mutant-fast --mutant-cap 64" \
  "fmut80_mc32_i64_nofv:8:64:--mutant-p 0.8 --mutant-fast --mutant-cap 32" \
  "fmut80_mc32_i64_w16:16:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast --mutant-cap 32"; do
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

echo "=== Part 2: fast-mutant seed-702 verdicts ($(date +%T))"
O=$P/verdict_fmut; mkdir -p $O
for spec in \
  "v_fmut50:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast" \
  "v_fmut80:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast" \
  "v_fmut80_mc32:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast --mutant-cap 32"; do
  IFS=: read -r tag extra <<< "$spec"
  [ -f $P/repeat_deep_$tag/run2/DONE ] && continue
  echo "=== $tag run2 ($(date +%T))"
  RUNS=2 TAG=$tag BP=16 EXTRA="$extra" PWC=16 RBIN=$B \
    bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_${tag}_run2.log 2>&1
done
python3 $A/verdict_pool.py $O \
  $P/repeat_deep_v_{p16,p16fvmut50,fmut50,fmut80,fmut80_mc32}/run2 || exit 1
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh); export LATTICE_CUDA_GRAPH=1
if [ ! -f $O/posts.done ]; then
  $D/bin/minions-engine.cycle lattice-pick \
    --spec "pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1:vprior=100:$D/nets/gen1356" \
    --positions $O/posts.bin --first 0 --count 99999 --threads 6 --inflight 32 \
    --checkpoints 4000,16000,32000 --out $O/posts.jsonl --refs $O/posts.refs.bin \
    > $O/posts.log 2>&1 && touch $O/posts.done
fi
python3 $A/verdict_an.py $O
echo "done ($(date +%T))"
