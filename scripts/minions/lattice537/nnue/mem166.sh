#!/bin/bash
# mem166 (2026-11-09): how many games fit at 3200 visits now? LATTICE_EVICT=1 + no sink trunks, 12 then 14 games x 64 in flight,
# 240 s each; RSS at 200 s (memguard kills at ~25.6 GB).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.evict3
for g in 12 14; do
  SP=$O/tmp_m166; rm -rf $SP; log=$O/mem166_$g.log
  LATTICE_EVICT=1 LATTICE_SINK_TRUNKS=0 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $BIN lattice-gen --out $SP --onnx $G --secs 240 \
    --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 3200 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 \
    --games $g --inflight 64 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 \
    --backup-p 16 --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; peak=0; for t in $(seq 1 23); do sleep 10; r=$(ps -o rss= -p $(pgrep -P $pid | head -1) 2>/dev/null); [ -n "$r" ] && [ $r -gt $peak ] && peak=$r; done; wait $pid
  echo "$(date +%H:%M) mem166 3200 x $g games, evict 1: peak rss $(( peak / 1024 )) MB | exit $? | $(grep -a -c -i panick $log) panics | $(grep -a 'new-turn descents' $log | tail -1 | grep -o 'new-turn descents: [0-9]*')" >> $R
  rm -rf $SP
done
