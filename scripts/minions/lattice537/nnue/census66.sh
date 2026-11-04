#!/bin/bash
# census66: tier-2 expansion census by stage (fates / moves / spawns) x (no child created / only top-prior children /
# some non-top child) in production-shaped self-play (dp on, arena, 24 games, 240 s) -- the ceiling for routing
# tier 2 between the NNUE (CPU) and the GPU. Starts after tput65.
cd /home/matir/playground
while pgrep -x tput65.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
CARGO_TARGET_DIR=target-ts2 nice -n 5 cargo build --release -p minions-engine > $O/census66.build 2>&1 || { echo "$(date +%H:%M) census66 BUILD FAILED" >> $R; exit 1; }
cp target-ts2/release/minions-engine $O/minions-engine.census
rm -rf $SP/lg_c66; log=$O/census66.log
STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.census lattice-gen --out $SP/lg_c66 --onnx $G --secs 240 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
  --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 \
  --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
echo "$(date +%H:%M) census66: $(grep -a 'expansion census' $log | tail -1 | sed 's/^ *//') | $(grep -a 'runner calls' $log | tail -1 | cut -c1-200)" >> $R
rm -rf $SP/lg_c66
