#!/bin/bash
# tput52: tput52 replicated in the opposite order (1 0 0 1) -- tput52 gave nh=1 only +1.1% descents / +1.5% game turns, pairs -1.2/+3.4%.
# 0.514 over 256; soak48 crash-free): the full generation shape (300 s self-play + rooted phase 0.15 / 190 s,
# backfill 48), cycle config (rp 0.25, inflight 16, 3 sessions, take), mirrored 0 1 1 0, cooldown 60 s.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.nh
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for nh in 1 0 0 1; do
  i=$((i + 1)); rm -rf $SP/lg_t52; log=$O/tput52_${i}_nh$nh.log
  STEPS_PLAN_NO_HANDOFF=$nh timeout 1200 $BIN lattice-gen --out $SP/lg_t52 --onnx $G --secs 300 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.15 --rooted-secs 190 --t2-backfill 48 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 --random-handicap \
    --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  tot=$(grep 'self-play totals' $log)
  echo "$(date +%H:%M) tput52 run $i nh $nh: $(echo "$tot" | cut -c1-110) | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep -o 't2 records[^,]*' $log | tail -1) | $(grep -c -i panick $log) panics | $(grep '300s:\|490s:' $log | tail -1 | cut -c1-160)" >> $R
  rm -rf $SP/lg_t52
  sleep 60
done
echo "$(date +%H:%M) tput52 done" >> $R
