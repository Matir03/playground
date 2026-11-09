#!/bin/bash
# mem162 (2026-11-09): lattice state eviction (LATTICE_EVICT=1) vs off, 3200 visits p16, 8 games x 64 in flight, sink trunks off, 240 s
# each (mem157's config): RSS at 200 s, census, eviction counters, turns.
cd /home/matir/playground
while pgrep -x ev161.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.evict2
for ev in 1 0; do
  SP=$O/tmp_m162; rm -rf $SP; log=$O/mem162_$ev.log
  LATTICE_EVICT=$ev LATTICE_SINK_TRUNKS=0 LATGEN_MEM=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $BIN lattice-gen --out $SP --onnx $G --secs 240 \
    --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 3200 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 \
    --games 8 --inflight 64 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 \
    --backup-p 16 --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 200; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid
  echo "$(date +%H:%M) mem162 evict $ev: rss at 200 s $(( ${rss:-0} / 1024 )) MB | $(grep -a -c -i panick $log) panics | $(grep -a 'state eviction' $log | tail -1 | sed 's/^ *//') | $(grep -a 'new-turn descents' $log | tail -1 | grep -o 'new-turn descents: [0-9]*') | $(grep -a 'memory (GB)' $log | tail -1 | sed 's/^ *//' | grep -oE 'nodes [0-9.]+|kids [0-9.]+|node-slack [0-9.]+|arena-held [0-9.]+|state: [a-z ]+ [0-9.]+|= [0-9.]+ accounted' | tr '\n' ',')" >> $R
  rm -rf $SP
done
