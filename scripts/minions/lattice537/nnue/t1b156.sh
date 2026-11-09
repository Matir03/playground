#!/bin/bash
# t1b156 (2026-11-09): do value batching and dropped sink trunks combine? In-process flip of value batching (t1b, 50 ms) with
# LATTICE_SINK_TRUNKS=0 in both arms, production config (800 visits, 24 games x 16 in flight), 600 s.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=$O/tmp_t156; rm -rf $SP; log=$O/t1b156.log
LATTICE_SINK_TRUNKS=0 LATTICE_SPAWN_INHERIT=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1 LATTICE_T1_ALL=1 \
  LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=t1b STEPS_DP_REALIZE=1 timeout 1200 $O/minions-engine.strunk lattice-gen --out $SP --onnx $G --secs 600 \
  --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 \
  --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --games 24 --inflight 16 > $log 2>&1
echo "$(date +%H:%M) t1b156 value batching on top of dropped sink trunks, 600 s flip: $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a -c -i panick $log) panics" >> $R
rm -rf $SP
