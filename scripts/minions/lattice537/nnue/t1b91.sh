#!/bin/bash
# t1b91: tier-1 batching (groups hold sink values until LATTICE_T1_MIN or LATTICE_T1_WAIT_US) via in-process flip t1b (arm 1 = on),
# 600 s each: (stages s, K 32, 3 ms), (stages fms, K 32, 3 ms), (stages fms, K 96, 6 ms).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
GEN="--onnx $G --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 \
  --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2"
for cfg in "s 32 3000" "fms 32 3000" "fms 96 6000"; do
  set -- $cfg; st=$1; k=$2; us=$3
  rm -rf $SP/lg_b91; log=$O/t1b91_${st}_$k.log
  LATTICE_SPAWN_INHERIT=1 LATTICE_INHERIT_STAGES=$st LATTICE_T1_MIN=$k LATTICE_T1_WAIT_US=$us LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=t1b STEPS_DP_REALIZE=1 \
    timeout 1200 $O/minions-engine.t1b lattice-gen --out $SP/lg_b91 --secs 600 $GEN > $log 2>&1
  echo "$(date +%H:%M) t1b91 tier-1 batching (arm 1) stages $st K $k wait $us us: $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a 'tier-1 batching' $log | tail -1 | sed 's/^ *//') | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call, busy [0-9]*% of wall (tier 1 [0-9]*%)') | $(grep -a -c -i panick $log) panics $(grep -a -c '^Error' $log) errors" >> $R
  rm -rf $SP/lg_b91
done
echo "$(date +%H:%M) t1b91 done" >> $R
