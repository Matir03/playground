#!/bin/bash
# tput63: games 16 vs 24 per process with memory readings (tput61: 32 > 16 by 3.3% but 32 games used 22G at 150 s). Cross-run mirrored 16 24 24 16 16 24.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for b in 16 24 24 16 16 24; do
  i=$((i + 1)); rm -rf $SP/lg_t63; log=$O/tput63_${i}_$b.log
  STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.arena lattice-gen --out $SP/lg_t63 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games $b --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 150; mem=$(free -g | awk '/Mem/ {print $3"G used "$7"G avail"}'); wait $pid
  echo "$(date +%H:%M) tput63 run $i games $b (dp on, arena): $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | mem at 150 s $mem | peak rss $(grep -o 'rss [0-9.]* *[GM]B' $log | tail -1) | $(grep -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_t63
  sleep 30
done
echo "$(date +%H:%M) tput63 done" >> $R
