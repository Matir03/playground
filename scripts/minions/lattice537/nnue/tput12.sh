#!/bin/bash
# Deferred tier-2 legality WITH dead-end resolution (2026-11-03, user: like the cheap walk -- an illegal end climbs its
# ancestors with exact prefix checks, killing (nogood) infeasible prefixes; a legal turn marks its path valid).
# STEPS_DEFER 0 vs 1, qprp2 lattice-gen 180 s, 3 sessions, ABBA x2.
cd /home/matir/playground
while pgrep -x run32kq.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.defer2
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for d in 0 1 1 0 0 1 1 0; do
  i=$((i + 1)); rm -rf $SP/lg_t12; log=$O/tput12_${i}_d$d.log
  STEPS_DEFER=$d timeout 600 $BIN lattice-gen --out $SP/lg_t12 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap \
    --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.5 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput12 run $i STEPS_DEFER=$d: $(grep 'self-play totals' $log | cut -c1-100) | $(grep "deferred legality" $log) | $(grep "taken on arrival" $log) | $(grep 'thread time:' $log | tail -1 | cut -c1-80) | $(grep 'widening descents' $log | tail -1 | grep -o 'widening descents [0-9]* ([0-9.]*% repeats)')" >> $R
  rm -rf $SP/lg_t12
  [ $i = 2 ] && grep -q "STEPS_DEFER=1: *self-play totals: [0-9]* expansions, [0-9]\{1,6\} values" $R && { echo "$(date +%H:%M) tput12 stopped early: defer run 2 under 1M values" >> $R; break; }
  sleep 60
done
echo "$(date +%H:%M) tput12 done" >> $R
