#!/bin/bash
# mem152 (2026-11-08): LATTICE_SINK_TRUNKS=0 (valued sinks drop their tier-1 trunk; built lattices compute it in their first expansion).
# (a) memory: 8 games at 3200 visits p16, 240 s, census + RSS (mem151 with trunks: RSS 17.86 GB, trunks 1.47, accounted 7.17).
# (b) throughput: in-process flip (LATTICE_FLIP_WHAT=sinktrunk, arm 1 drops) at 3200 x 8 games, 600 s.
# (c) the same flip in the production config (800 visits max, 24 games), 600 s.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
BIN=$O/minions-engine.strunk
common="--start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2"
rm -rf $SP/lg_m152; log=$O/mem152a.log
LATTICE_SINK_TRUNKS=0 LATGEN_MEM=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $BIN lattice-gen --out $SP/lg_m152 --onnx $G --secs 240 \
  --n1 3200 --games 8 --inflight 64 --backup-p 16 $common > $log 2>&1 &
pid=$!; sleep 200; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid
echo "$(date +%H:%M) mem152a NO sink trunks, 3200 x 8 games: rss at 200 s $(( ${rss:-0} / 1024 )) MB (with: 17858) | $(grep -a 'memory (GB)' $log | tail -1 | sed 's/^ *//' | cut -c1-200)" >> $R
for cfg in "b 3200 8 64 16" "c 800 24 16 inf"; do
  set -- $cfg; arm=$1; n1=$2; g=$3; inf=$4; bp=$5
  rm -rf $SP/lg_m152; log=$O/mem152$arm.log
  LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=sinktrunk LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 1200 $BIN lattice-gen --out $SP/lg_m152 --onnx $G --secs 600 \
    --n1 $n1 --games $g --inflight $inf --backup-p $bp $common > $log 2>&1
  echo "$(date +%H:%M) mem152$arm flip sink trunks (arm1 drops), $n1 visits x $g games: $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a 'runner:' $log | tail -1 | cut -c1-80) | $(grep -a -c -i panick $log) panics" >> $R
done
rm -rf $SP/lg_m152
echo "$(date +%H:%M) mem152 done" >> $R
