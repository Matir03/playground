#!/bin/bash
# Production concurrency sweep (2026-11-03: CPU savings ~5% of samples did not move throughput -> runner pipeline?):
# qprp2 lattice-gen 180 s; games per worker / workers / lattice sessions (search per game unchanged: inflight 8).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.memo
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
i=0
# 16:51 base RSS 16.7 GB -> no 24-game configs (RAM budget ~24 GB)
for v in "s3|16|16|3" "w20|20|16|2" "base|16|16|2" "s3|16|16|3" "w20s3|20|16|3"; do
  IFS='|' read -r tag w g s <<< "$v"
  i=$((i + 1)); rm -rf $SP/lg_t9; log=$O/tput9_${i}_$tag.log
  ( while true; do $SMI --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $log.smi &
  sp=$!
  /usr/bin/time -v timeout 600 $BIN lattice-gen --out $SP/lg_t9 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 --workers $w --games $g --inflight 8 --ramp-secs 60 --random-handicap \
    --lattice-sessions $s --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.5 --reuse-level 2 > $log 2>&1
  kill $sp 2>/dev/null
  echo "$(date +%H:%M) tput9 run $i $tag (workers $w games $g sessions $s): $(grep 'self-play totals' $log | cut -c1-100) | $(grep '^runner:' $log | cut -c1-75) | GPU $(awk '{u+=$1;n++} END {if (n) printf "%.0f%%", u/n}' $log.smi) | RSS $(grep 'Maximum resident' $log | awk '{printf "%.1f GB", $6/1e6}') | CPU $(grep 'Percent of CPU' $log | awk '{print $7}')" >> $R
  rm -rf $SP/lg_t9
  sleep 60
done
echo "$(date +%H:%M) tput9 done" >> $R
