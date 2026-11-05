#!/bin/bash
# mem76: is the ~0.15 GB/game of unaccounted RSS allocator retention? mimalloc purge delay 0 (P) vs default (D), 24 games, si on,
# 240 s, order D P P D; RSS at 200 s + new-turn descents (throughput cost of purging).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for c in D P P D; do
  i=$((i + 1)); rm -rf $SP/lg_m76; log=$O/mem76_${i}_$c.log
  if [ $c = P ]; then export MIMALLOC_PURGE_DELAY=0; else unset MIMALLOC_PURGE_DELAY; fi
  LATGEN_MEM=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.si lattice-gen --out $SP/lg_m76 --onnx $G --secs 240 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 200; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid
  echo "$(date +%H:%M) mem76 run $i $c (purge delay ${MIMALLOC_PURGE_DELAY:-default}): rss at 200 s $(( ${rss:-0} / 1024 )) MB | $(grep -a 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep -a 'memory (GB)' $log | tail -1 | grep -o '= [0-9.]* accounted')" >> $R
  rm -rf $SP/lg_m76; sleep 30
done
unset MIMALLOC_PURGE_DELAY
echo "$(date +%H:%M) mem76 done" >> $R
