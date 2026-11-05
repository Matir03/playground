#!/bin/bash
# mem79: root-lattice share of lattice-node memory (24 games, slim build, si on, 240 s).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
for g in 24; do
  rm -rf $SP/lg_m79; log=$O/mem79_$g.log
  MIMALLOC_SHOW_STATS=1 LATGEN_MEM=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.census3 lattice-gen --out $SP/lg_m79 --onnx $G --secs 240 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games $g --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 200; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid
  echo "$(date +%H:%M) mem79 games $g: rss at 200 s $(( ${rss:-0} / 1024 )) MB | $(grep -a 'memory (GB)' $log | tail -1 | sed 's/^ *//')" >> $R
  rm -rf $SP/lg_m79
done
echo "$(date +%H:%M) mem79 done" >> $R
