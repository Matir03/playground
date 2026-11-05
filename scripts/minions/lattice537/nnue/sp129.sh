#!/bin/bash
# sp129: do value batching (hold all values, 50 ms epochs; +8.3% alone in t1all98) and the in-flight ramp (R12 max 64; sp128) stack?
# Self-play 800/max, 24 games, ramp on throughout, in-process flip of the batching (LATTICE_FLIP_WHAT=t1b, 60 s arms), 300 s.
cd /home/matir/playground
while pgrep -x sp128.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
rm -rf $SP/lg_s129; log=$O/sp129.log
LATTICE_IFR=12 LATTICE_SPAWN_INHERIT=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1 LATTICE_T1_ALL=1 \
  LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=t1b STEPS_DP_REALIZE=1 timeout 900 $O/minions-engine.adv lattice-gen --out $SP/lg_s129 --onnx $G --secs 300 \
  --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 \
  --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --games 24 --inflight 64 > $log 2>&1
echo "$(date +%H:%M) sp129 ramp R12/64 + value batching flip: $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call, busy [0-9]*% of wall (tier 1 [0-9]*%)') | $(grep -a -c -i panick $log) panics" >> $R
rm -rf $SP/lg_s129
