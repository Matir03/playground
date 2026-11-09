#!/bin/bash
# mem151 (2026-11-08, user: more games at 3200 visits): memory census of self-play at 3200 visits (p16 backup), 8 and 16 games, 240 s
# each: RSS at 200 s + LATGEN_MEM census -> marginal GB/game at 3200 and its largest classes (mem78 at 800: 0.39 GB/game, fixed ~7 GB).
cd /home/matir/playground
while pgrep -x ft150.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
for g in 8 16; do
  rm -rf $SP/lg_m151; log=$O/mem151_$g.log
  LATGEN_MEM=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $D/bin/minions-engine.ui lattice-gen --out $SP/lg_m151 --onnx $G --secs 240 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 3200 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games $g --inflight 64 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p 16 --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 200; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid
  echo "$(date +%H:%M) mem151 3200 visits, games $g: rss at 200 s $(( ${rss:-0} / 1024 )) MB | $(grep -a 'memory (GB)' $log | tail -1 | sed 's/^ *//')" >> $R
  rm -rf $SP/lg_m151
done
echo "$(date +%H:%M) mem151 done" >> $R
