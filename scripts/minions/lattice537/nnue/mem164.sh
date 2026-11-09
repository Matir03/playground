#!/bin/bash
# mem164 (2026-11-09): mem162 was confounded (the evict arm ran with the whole machine 2x slower: GPU ms/call 6.35 vs 2.95), so ABBA
# (off, on, on, off), GPU clocks/temp logged; memory compared per node and at equal work.
cd /home/matir/playground
while pgrep -x ev163.sh > /dev/null || pgrep -x mem162.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.evict2
i=0
for ev in 0 1 1 0; do
  i=$((i+1)); SP=$O/tmp_m164; rm -rf $SP; log=$O/mem164_$i.log
  nvidia-smi.exe --query-gpu=clocks.sm,clocks.mem,power.draw,utilization.gpu,temperature.gpu --format=csv,noheader,nounits -l 2 > $O/mem164_$i.clk 2>/dev/null &
  sp=$!
  LATTICE_EVICT=$ev LATTICE_SINK_TRUNKS=0 LATGEN_MEM=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $BIN lattice-gen --out $SP --onnx $G --secs 240 \
    --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 3200 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 \
    --games 8 --inflight 64 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 \
    --backup-p 16 --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 200; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid; kill $sp 2>/dev/null
  clk=$(tr -d '\r' < $O/mem164_$i.clk | awk -F', ' '{s+=$1; m+=$2; p+=$3; u+=$4; t+=$5; n++} END {printf "sm %.0f mem %.0f MHz %.1f W util %.0f%% temp %.0f C", s/n, m/n, p/n, u/n, t/n}')
  echo "$(date +%H:%M) mem164 run $i evict $ev: rss at 200 s $(( ${rss:-0} / 1024 )) MB | $(grep -a -c -i panick $log) panics | $clk | $(grep -a 'state eviction' $log | tail -1 | sed 's/^ *//') | $(grep -a 'new-turn descents' $log | tail -1 | grep -o 'new-turn descents: [0-9]*') | $(grep -a 'runner:' $log | tail -1 | grep -o '[0-9.]* ms/call') | $(grep -a 'memory (GB)' $log | tail -1 | sed 's/^ *//' | grep -oE '^memory \(GB\): nodes [0-9.]+|kids [0-9.]+|arena-held [0-9.]+|node count [0-9.]+M|state: [a-z ]+ [0-9.]+|= [0-9.]+ accounted' | tr '\n' ',')" >> $R
  rm -rf $SP
done
