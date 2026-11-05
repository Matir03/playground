#!/bin/bash
# t1all98: hold ALL value requests (LATTICE_T1_ALL=1: openings, rooted, node values too) in release epochs, production config, flip t1b, 600 s each:
# (stages s, epoch 2 ms), (stages s, epoch 5 ms), (stages fms, epoch 3 ms); wait cap 3x the epoch.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
GEN="--onnx $G --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 \
  --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2"
for cfg in "s 50000" "s 100000"; do
  set -- $cfg; st=$1; ep=$2; k=100000; us=$((ep * 3))
  rm -rf $SP/lg_a98; log=$O/t1all98_${st}_$ep.log
  LATTICE_SPAWN_INHERIT=1 LATTICE_INHERIT_STAGES=$st LATTICE_T1_MIN=$k LATTICE_T1_WAIT_US=$us LATTICE_T1_EPOCH_US=$ep LATTICE_T1_HOLD_IDLE=1 LATTICE_T1_ALL=1 LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=t1b STEPS_DP_REALIZE=1 \
    timeout 1200 $O/minions-engine.t1all lattice-gen --out $SP/lg_a98 --secs 600 $GEN > $log 2>&1
  echo "$(date +%H:%M) t1all98 tier-1 batching (arm 1) stages $st epoch $ep us: $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a 'tier-1 batching' $log | tail -1 | sed 's/^ *//') | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call, busy [0-9]*% of wall (tier 1 [0-9]*%)') | $(grep -a -c -i panick $log) panics $(grep -a -c '^Error' $log) errors" >> $R
  rm -rf $SP/lg_a98
done
echo "$(date +%H:%M) t1all98 done" >> $R
