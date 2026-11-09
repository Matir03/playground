#!/bin/bash
# thr168 (2026-11-09; rerun with evict4 after the follow-mode rebuild mismatch): does the eviction build cost self-play throughput? Production config (start_cycle's env: no sink trunks, value
# batching; 800 visits, 24 games x 16 in flight), current cycle binary (A, 38b7977, no boxed states) vs the eviction build with
# LATTICE_EVICT=1 (B), order ABBA BAAB, 300 s each; new-turn descents per run.
cd /home/matir/playground
while pgrep -x soak169.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
A=$D/bin/minions-engine.cycle; B=$O/minions-engine.evict4
i=0
for arm in A B B A B A A B; do
  i=$((i+1)); SP=$O/tmp_t168; rm -rf $SP; log=$O/thr168_$i.log
  if [ $arm = A ]; then BIN=$A; EV=0; else BIN=$B; EV=1; fi
  LATTICE_EVICT=$EV LATTICE_SINK_TRUNKS=0 LATTICE_T1_ALL=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1 \
    LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 900 $BIN lattice-gen --out $SP --onnx $G --secs 300 --start-turn-mean 10 --seed 4242 \
    --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap \
    --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain \
    --reuse-p 0.25 --reuse-level 2 --games 24 --inflight 16 > $log 2>&1
  echo "$(date +%H:%M) thr168 run $i arm $arm: exit $? | $(grep -a -c -i panick $log) panics | $(grep -a 'new-turn descents' $log | tail -1 | grep -o 'new-turn descents: [0-9]*') | $(grep -a 'runner:' $log | tail -1 | grep -o '[0-9.]* ms/call') | $(grep -a 'state eviction' $log | tail -1 | sed 's/^ *//')" >> $R
  rm -rf $SP
done
echo "$(date +%H:%M) thr168 done" >> $R
