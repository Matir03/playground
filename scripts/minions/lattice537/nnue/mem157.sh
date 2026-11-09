#!/bin/bash
# mem157 (2026-11-09): where the arena slack goes (arena-held 4.40 GB vs ~3.1 used at 16 games): census with arena-used (handed out,
# abandoned growth copies included) and the lattice count; 3200 visits p16, 8 games, sink trunks off, 240 s.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=$O/tmp_m157; rm -rf $SP; log=$O/mem157.log
LATTICE_SINK_TRUNKS=0 LATGEN_MEM=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.census3 lattice-gen --out $SP --onnx $G --secs 240 \
  --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 3200 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 \
  --games 8 --inflight 64 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 \
  --backup-p 16 --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
pid=$!; sleep 200; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid
echo "$(date +%H:%M) mem157 3200 x 8, no sink trunks: rss at 200 s $(( ${rss:-0} / 1024 )) MB | $(grep -a 'memory (GB)' $log | tail -1 | sed 's/^ *//')" >> $R
rm -rf $SP
