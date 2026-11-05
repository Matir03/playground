#!/bin/bash
# sx90: inheritance beyond spawns. In-process flip sx (60 s arms, 600 s): arm 0 spawns only, arm 1 LATTICE_INHERIT_STAGES2;
# first fms, then ms. Then strength of the better: t1x... (stages are env-wide, so strength runs as two binaries' env) -- see sx91.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
GEN="--onnx $G --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 \
  --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2"
for st in fms ms; do
  rm -rf $SP/lg_x90; log=$O/sx90_$st.log
  LATTICE_SPAWN_INHERIT=1 LATTICE_INHERIT_STAGES=s LATTICE_INHERIT_STAGES2=$st LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=sx STEPS_DP_REALIZE=1 \
    timeout 1200 $O/minions-engine.sx lattice-gen --out $SP/lg_x90 --secs 600 $GEN > $log 2>&1
  echo "$(date +%H:%M) sx90 flip inheritance stages $st (arm 1) vs s: $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a 'spawn-prior inheritance' $log | tail -1 | sed 's/^ *//') | $(grep -a -c -i panick $log) panics $(grep -a -c '^Error' $log) errors" >> $R
  rm -rf $SP/lg_x90
done
echo "$(date +%H:%M) sx90 done" >> $R
