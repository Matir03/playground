#!/bin/bash
# tput56: workers 16 vs 20 with the exact DP realizer on (tput55 DP-on run: CPU 65-75% busy, GPU 72-82% at its
# thermal cap) -- is there CPU headroom to use now? Cross-run mirrored 16 20 20 16 16 20, 180 s no-walk, dp on.
# Then prof56: call graph with dp on (for the arena work). Starts after night75.
cd /home/matir/playground
while pgrep -x night75.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.dp2
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for w in 16 20 20 16 16 20; do
  i=$((i + 1)); rm -rf $SP/lg_t56; log=$O/tput56_${i}_w$w.log
  STEPS_DP_REALIZE=1 timeout 600 $BIN lattice-gen --out $SP/lg_t56 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers $w --games $w --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput56 run $i workers $w (dp on): $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_t56
  sleep 30
done
echo "$(date +%H:%M) tput56 done" >> $R
