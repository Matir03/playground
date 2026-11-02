#!/bin/bash
# Steady-state SELF-PLAY throughput (2026-11-01 night): lattice-gen with the cycle's generation flags (16 workers x 16
# games, in-flight 8, 2 sessions, CUDA graphs, t2 cache, max backup) on gen1365, 240 s, no rooted phase; runner report
# at the end. Arms: default (wait 1500 us, pinned staging on) vs LATTICE_WAIT_US=0 vs pinned off. Output to scratch.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; BIN=$O/minions-engine.pin; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
# satcap14 (2026-11-02): production self-play is GPU-bound on tier 2 (~62% of GPU time, ~110k expansions/s); quickp
# (quick completion at fresh lattice nodes, plain PUCT at visited ones) halved tier-2 rows per search in matches but is
# NOT in the cycle's self-play flags. Self-play throughput: default vs quickp vs quickp + rp2 (reuse 0.5, level 2).
for v in "base|" "quickp|--quick --quick-visited-plain" "qrp2|--quick --quick-visited-plain --reuse-p 0.5 --reuse-level 2"; do
  IFS='|' read -r tag extra <<< "$v"; w=1500; pin=1
  rm -rf $SP/lg_$tag; log=$O/satcap14_$tag.log
  ( while true; do $SMI --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $log.smi &
  sp=$!
  LATTICE_WAIT_US=$w LATTICE_PINNED=$pin timeout 900 $BIN lattice-gen --out $SP/lg_$tag --onnx $G --secs 240 --start-turn-mean 10 --seed 4242 \
    --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 8 --ramp-secs 60 \
    --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf $extra > $log 2>&1
  kill $sp 2>/dev/null
  util=$(awk -F', ' '{u+=$1; p+=$2; n++} END {if (n) printf "GPU %.0f%%, %.0f W", u/n, p/n}' $log.smi)
  echo "$(date +%H:%M) satcap14 $tag (lattice-gen self-play, $tag: $extra): $(grep 'self-play totals' $log | cut -c1-120) | $(grep '^runner:' $log | sed 's/; calls tier-1.*//' | cut -c1-420) | $util" >> $R
  rm -rf $SP/lg_$tag
done
echo "$(date +%H:%M) satcap14 done" >> $R
