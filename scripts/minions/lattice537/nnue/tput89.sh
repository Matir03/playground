#!/bin/bash
# tput89: supply via more games (no in-flight strength cost): 24 vs 36 games (smaps88: +0.40 GB/game, 36 ~ 20.5 GB), si on, slim build,
# 180 s, mirrored 24 36 36 24 24 36; memguard is armed.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for g in 24 36 36 24 24 36; do
  i=$((i + 1)); rm -rf $SP/lg_t89; log=$O/tput89_${i}_$g.log
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.slim lattice-gen --out $SP/lg_t89 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games $g --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 150; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid
  echo "$(date +%H:%M) tput89 run $i games $g: $(grep -a 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | rss at 150 s $(( ${rss:-0} / 1024 )) MB | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call') | $(grep -a -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_t89; sleep 30
done
echo "$(date +%H:%M) tput89 done" >> $R
