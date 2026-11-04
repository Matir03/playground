#!/bin/bash
# tput47: STEPS_PLAN_NO_HANDOFF=1 (end plan-unknown queries instead of a 1000-node atomic search; exact46: costs 1140 of
# 1.33M witnesses per 180 s, saves ~86 thread-s = ~3% worker time). Cannot flip in-process (changing legality mid-run
# breaks lattice invariants, cf. tput41), so cross-run, mirrored 0 1 1 0 0 1, 180 s each, 30 s cooldown. Throughput only.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.noh
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for nh in 0 1 1 0 0 1; do
  i=$((i + 1)); rm -rf $SP/lg_t47; log=$O/tput47_${i}_nh$nh.log
  STEPS_PLAN_NO_HANDOFF=$nh timeout 600 $BIN lattice-gen --out $SP/lg_t47 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput47 run $i no-handoff $nh: $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep 'plan hand-offs' $log | sed 's/^ *//') | $(grep -c -i panic $log) panics" >> $R
  rm -rf $SP/lg_t47
  sleep 30
done
echo "$(date +%H:%M) tput47 done" >> $R
