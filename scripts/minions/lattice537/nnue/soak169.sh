#!/bin/bash
# soak169 (2026-11-09): thr168 run 2 hit a rebuild mismatch (follow mode rewrote a parent's kid witness after the kid existed; fixed:
# pin). Soak the production self-play config with LATTICE_EVICT=2 (stress: rebuilds constantly) and then 1, 300 s each, before
# the throughput ABBA (thr168).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.evict4
for ev in 2 1; do
  SP=$O/tmp_s169; rm -rf $SP; log=$O/soak169_$ev.log
  LATTICE_EVICT=$ev LATGEN_MEM=1 LATTICE_SINK_TRUNKS=0 LATTICE_T1_ALL=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1 \
    LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 RUST_BACKTRACE=1 timeout 900 $BIN lattice-gen --out $SP --onnx $G --secs 300 --start-turn-mean 10 --seed 4243 \
    --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.15 --rooted-secs 60 --t2-take --lview --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap \
    --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain \
    --reuse-p 0.25 --reuse-level 2 --games 24 --inflight 16 > $log 2>&1
  echo "$(date +%H:%M) soak169 evict $ev (production config + rooted phase): exit $? | $(grep -a -c -i panick $log) panics | $(grep -a 'state eviction' $log | tail -1 | sed 's/^ *//') | $(grep -a 'new-turn descents' $log | tail -1 | grep -o 'new-turn descents: [0-9]*') | widen_followed $(grep -a -o 'followed [0-9]*' $log | tail -1)" >> $R
  rm -rf $SP
  grep -a -q -i panick $log && { echo "$(date +%H:%M) soak169 STOP: panic at evict $ev, thr168 not started" >> $R; exit 1; }
done
setsid nohup scripts/minions/lattice537/nnue/thr168.sh < /dev/null > /dev/null 2>&1 &
