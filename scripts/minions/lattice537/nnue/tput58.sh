#!/bin/bash
# tput58: no hand-off (STEPS_PLAN_NO_HANDOFF=1) on top of dp + arena: the 1000-node plan hand-offs are the last atomic-dfs time (~36 thread-s per 180 s). Cross-run mirrored off on on off off on.
cd /home/matir/playground
while pgrep -x tput57.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for b in 0 1 1 0 0 1; do
  i=$((i + 1)); rm -rf $SP/lg_t58; log=$O/tput58_${i}_$b.log
  STEPS_PLAN_NO_HANDOFF=$b STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.arena lattice-gen --out $SP/lg_t58 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput58 run $i nh $b (dp on, arena): $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | peak rss $(grep -o 'rss [0-9.]* *[GM]B' $log | tail -1) | $(grep -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_t58
  sleep 30
done
echo "$(date +%H:%M) tput58 done" >> $R
