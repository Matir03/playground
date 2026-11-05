#!/bin/bash
# mem86: where is the fixed ~7 GB? RSS at 2 games for lattice sessions 1/3 and t2 cache 2048/0 (each runner holds 12 CUDA-graph
# TensorRT sessions: tier 1 x5 buckets, tier 2 x7). 100 s runs, RSS at 80 s.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
for cfg in "3 2048" "1 2048" "3 0" "1 0"; do
  set -- $cfg; ses=$1; cache=$2
  rm -rf $SP/lg_m86; log=$O/mem86_${ses}_$cache.log
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 300 $O/minions-engine.slim lattice-gen --out $SP/lg_m86 --onnx $G --secs 100 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 2 --inflight 16 --ramp-secs 10 \
    --random-handicap --lattice-sessions $ses --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb $cache --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 80; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid
  echo "$(date +%H:%M) mem86 2 games, sessions $ses, t2 cache $cache MB: rss at 80 s $(( ${rss:-0} / 1024 )) MB" >> $R
  rm -rf $SP/lg_m86; sleep 10
done
echo "$(date +%H:%M) mem86 done" >> $R
