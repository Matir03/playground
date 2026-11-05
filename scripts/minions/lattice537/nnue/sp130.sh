#!/bin/bash
# sp130: the self-play in-flight ramp, measured in-process (sequential runs drift ~10%): LATTICE_IFR=12 on, --inflight 16 (arm 0: the ramp's
# floor = plain 16) vs LATTICE_INFLIGHT2=64 (arm 1: ramp R12 up to 64), flipped every 60 s (LATTICE_FLIP_WHAT=inflight), 600 s. 800/max, 24 games.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
rm -rf $SP/lg_s130; log=$O/sp130.log
LATTICE_IFR=12 LATTICE_INFLIGHT2=64 LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=inflight LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 1200 $O/minions-engine.adv lattice-gen \
  --out $SP/lg_s130 --onnx $G --secs 600 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 \
  --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --games 24 --inflight 16 > $log 2>&1
echo "$(date +%H:%M) sp130 ramp flip (arm0 16, arm1 R12 to 64): $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call') | $(grep -a -c -i panick $log) panics" >> $R
rm -rf $SP/lg_s130
