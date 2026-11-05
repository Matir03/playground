#!/bin/bash
# mem87: is the fixed ~6.3 GB the opening pipeline (--pipeline 768 openings at once; the opening pool file is empty)?
# 24 games, si on, slim build, 240 s, pipeline 768 / 64 / 0 / 768 / 64 / 0: RSS at 200 s + new-turn descents.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for pl in 768 64 0 0 64 768; do
  i=$((i + 1)); rm -rf $SP/lg_m87; log=$O/mem87_${i}_$pl.log
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.slim lattice-gen --out $SP/lg_m87 --onnx $G --secs 240 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --pipeline $pl > $log 2>&1 &
  pid=$!; sleep 200; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid
  echo "$(date +%H:%M) mem87 run $i pipeline $pl: rss at 200 s $(( ${rss:-0} / 1024 )) MB | $(grep -a 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep -a -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_m87; sleep 20
done
echo "$(date +%H:%M) mem87 done" >> $R
