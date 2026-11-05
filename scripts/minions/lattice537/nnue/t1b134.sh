#!/bin/bash
# t1b134: confirm value batching (hold all value requests, 50 ms epochs; t1all98 300 s: 1.083) over 600 s, in-process flip (t1b), production
# self-play config (800/max, 24 games x 16 in flight, si + dp).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
rm -rf $SP/lg_t134; log=$O/t1b134.log
LATTICE_SPAWN_INHERIT=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1 LATTICE_T1_ALL=1 \
  LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=t1b STEPS_DP_REALIZE=1 timeout 1200 $D/bin/minions-engine.ui lattice-gen --out $SP/lg_t134 --onnx $G --secs 600 \
  --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 \
  --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --games 24 --inflight 16 > $log 2>&1
echo "$(date +%H:%M) t1b134 value batching 50 ms, 600 s flip: $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a -c -i panick $log) panics" >> $R
rm -rf $SP/lg_t134
