#!/bin/bash
# mem75: per-game memory census (LATGEN_MEM) at 24 and 32 games, si on, 240 s each -- what to trim so ~64 games fit
# (needed to feed tier 2 at its ~1024-row knee and tier 1 at ~512 without more in-flight per game).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
for g in 24 32; do
  rm -rf $SP/lg_m75; log=$O/mem75_$g.log
  LATGEN_MEM=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.si lattice-gen --out $SP/lg_m75 --onnx $G --secs 240 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games $g --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 200; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1) 2>/dev/null || ps -o rss= -p $pid); smem=$(free -g | awk '/Mem/ {print $3"G used"}'); wait $pid
  echo "$(date +%H:%M) mem75 games $g: rss at 200 s $((${rss:-0} / 1048576)) GB ($smem) | $(grep -a 'live lattices' $log | tail -1 | grep -o 'live lattices.*') | $(grep -a -A2 'live lattices' $log | grep -a -v 'live lattices\|witnesses' | tail -1 | sed 's/^ *//' | cut -c1-400)" >> $R
  rm -rf $SP/lg_m75
done
echo "$(date +%H:%M) mem75 done" >> $R
