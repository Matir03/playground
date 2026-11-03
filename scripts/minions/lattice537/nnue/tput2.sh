#!/bin/bash
# Steady-state end-to-end tier-1 throughput with the GPU (2026-11-03): t1_cpu_ceiling with CEIL_ONNX (the real TRT
# evaluator, CUDA graphs) -- whole 800-visit searches on 120 match positions, T threads (games), in-flight 16.
# tput1's matches were too short (late openings) to show steady state.
cd /home/matir/playground
while pgrep -x tput1.sh > /dev/null; do sleep 15; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; T=$O/ceil_bench.test
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
for v in "default_m6e|m6e|$W|20" "default_m6e|m6e|$W|40" "fc3x64_m6e|m6e|$W,rx=1,fc=3,fxt=64|20" "fc3x64_m6e|m6e|$W,rx=1,fc=3,fxt=64|40" \
         "fc3_slot_pwi4|m5e|$W,rx=1,fc=3,fxt=64,pwi=4,slot=$O/s3/slot.bin|40" "fc3_slot_wod|m5e|$W,rx=1,fc=3,fxt=64,wod=1,slot=$O/s3/slot.bin|40" \
         "fc3_slot_wod|m5e|$W,rx=1,fc=3,fxt=64,wod=1,slot=$O/s3/slot.bin|64"; do
  IFS='|' read -r name net opts thr <<< "$v"
  log=$O/tput2_${name}_t$thr.log
  ( while true; do $SMI --query-gpu=utilization.gpu,power.draw,clocks.sm --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $log.smi &
  sp=$!
  LATTICE_CUDA_GRAPH=1 CEIL_ONNX=$G CHEAP_NET=$O/$net/n8.bin CEIL_POS=$O/game_pool3.bin CEIL_THREADS=$thr CEIL_N=120 CEIL_OPTS="$opts" \
    timeout 900 $T --ignored --nocapture t1_cpu_ceiling > $log 2>&1
  kill $sp 2>/dev/null
  util=$(awk -F', ' '{u+=$1; p+=$2; c+=$3; n++} END {if (n) printf "GPU %.0f%%, %.0f W, %.0f MHz", u/n, p/n, c/n}' $log.smi)
  echo "$(date +%H:%M) tput2 $name threads $thr: $(grep 't1 ceiling' $log | sed 's/.*opts [^:]*: //' | cut -c1-140) | $(grep '^runner:' $log | cut -c1-90) | $util" >> $R
done
echo "$(date +%H:%M) tput2 done" >> $R
