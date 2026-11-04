#!/bin/bash
# soak48: STEPS_PLAN_NO_HANDOFF=1 self-play soak (necro_kill now always hands off) -- 2 x 900 s production-shaped
# lattice-gen, counting panics / errors, so an adoption has no empty-root crash risk. Starts after night73.
cd /home/matir/playground
while pgrep -x night73.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.nh
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
for i in 1 2; do
  rm -rf $SP/lg_s48; log=$O/soak48_$i.log
  STEPS_PLAN_NO_HANDOFF=1 timeout 1500 $BIN lattice-gen --out $SP/lg_s48 --onnx $G --secs 900 --start-turn-mean 10 --seed $((4242 + i)) --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) soak48 run $i (nh=1, 900 s): exit $? | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | games $(grep -o 'games [0-9]*' $log | tail -1) | panics $(grep -c -i panick $log) errors $(grep -c '^Error' $log)" >> $R
  rm -rf $SP/lg_s48
done
echo "$(date +%H:%M) soak48 done" >> $R
