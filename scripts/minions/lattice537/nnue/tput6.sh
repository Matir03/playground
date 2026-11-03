#!/bin/bash
# Deferred legality in PRODUCTION tier 2 (2026-11-03): STEPS_DEFER=1 skips the fast realizer / constructor / deferred exact
# searches for intermediate options (relaxation kept); the last mover's exact check certifies complete turns.
# Throughput only: qprp2 lattice-gen 180 s, ABBA (0,1,1,0). Witness checks were ~20% of worker thread time.
cd /home/matir/playground
while pgrep -x night66.sh > /dev/null; do sleep 15; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; BIN=$O/minions-engine.defer; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
i=0
for d in 0 1 1 0; do
  i=$((i + 1)); rm -rf $SP/lg_d$i; log=$O/tput6_${i}_d$d.log
  ( while true; do $SMI --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $log.smi &
  sp=$!
  STEPS_DEFER=$d timeout 900 $BIN lattice-gen --out $SP/lg_d$i --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 \
    --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 8 --ramp-secs 60 \
    --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf \
    --quick --quick-visited-plain --reuse-p 0.5 --reuse-level 2 > $log 2>&1
  kill $sp 2>/dev/null
  util=$(awk -F', ' '{u+=$1; p+=$2; n++} END {if (n) printf "GPU %.0f%%, %.0f W", u/n, p/n}' $log.smi)
  echo "$(date +%H:%M) tput6 run $i STEPS_DEFER=$d: $(grep 'self-play totals' $log | cut -c1-110) | $(grep 'thread time:' $log | tail -1 | cut -c1-90) | $(grep '^runner:' $log | cut -c1-60) | $util" >> $R
  rm -rf $SP/lg_d$i
  sleep 60
done
echo "$(date +%H:%M) tput6 done" >> $R
