#!/bin/bash
# tput49: with no hand-off (nh=1) a plan verify's "impossible" and "unknown" end the same way, so the 25-node shallow
# verifies (exact44: 3.9M / 180 s, 155 thread-s ~5% of worker time, only 7k witnesses found) buy only those finds.
# PLAN_VERIFY_SHALLOW 25 vs 0, both nh=1; cross-run mirrored x3 (legality change, no in-process flip). Reports plan
# finds too. Starts after soak48.
cd /home/matir/playground
while pgrep -x soak48.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.nh
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for sh in 25 0 0 25 25 0; do
  i=$((i + 1)); rm -rf $SP/lg_t49; log=$O/tput49_${i}_sh$sh.log
  STEPS_PLAN_NO_HANDOFF=1 PLAN_VERIFY_SHALLOW=$sh timeout 600 $BIN lattice-gen --out $SP/lg_t49 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput49 run $i shallow $sh: $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep 'exact search:' $log | grep -o 'plan-space found [0-9]* impossible [0-9]*') | $(grep -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_t49
  sleep 30
done
echo "$(date +%H:%M) tput49 done" >> $R
