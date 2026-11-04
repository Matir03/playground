#!/bin/bash
# exact43: what ends the 3.4M "out-of-budget" exact queries (exact42: they average ~52 budget nodes, far under the
# 1000 budget, so most must stop on the transposition-hit cap = 4 x budget). STEPS_EXACT_HIT_MULT 1 vs 4 (default):
# outcome counts (found / impossible / unknown -- precise) and new t1 turns (cross-run, noisy). Mirrored x3, 180 s.
# Outcomes change which options count as legal: any adoption needs a strength test (user's call).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.xb
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for hm in 4 1 1 4 4 1; do
  i=$((i + 1)); rm -rf $SP/lg_e43; log=$O/exact43_${i}_hm$hm.log
  STEPS_EXACT_HIT_MULT=$hm timeout 600 $BIN lattice-gen --out $SP/lg_e43 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) exact43 run $i hit-mult $hm: $(grep 'exact search:' $log | sed 's/^ *//' | cut -c1-200) | $(grep 'exact search nodes' $log | sed 's/^ *//') | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep -c -i panic $log) panics" >> $R
  rm -rf $SP/lg_e43
  sleep 30
done
echo "$(date +%H:%M) exact43 done" >> $R
