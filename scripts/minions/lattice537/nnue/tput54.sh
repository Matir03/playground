#!/bin/bash
# tput54: STEPS_DP_REALIZE=1 (exact DP realizer for complete declarations without the necromancer declared: ~2 us vs 112 us exact, 0 misses on 67k corpus declarations) vs off; cross-run mirrored x3, 180 s no-walk; legality changes (more witnesses), strength separate.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.dp
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for nh in 0 1 1 0 0 1; do
  i=$((i + 1)); rm -rf $SP/lg_t54; log=$O/tput54_${i}_nh$nh.log
  STEPS_DP_REALIZE=$nh timeout 600 $BIN lattice-gen --out $SP/lg_t54 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput54 run $i dp $nh: $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep 'exact search:' $log | sed 's/^ *//' | cut -c1-150) | $(grep 'exact dfs by budget' $log | sed 's/^ *//' | cut -c1-260) | $(grep -c -i panic $log) panics" >> $R
  rm -rf $SP/lg_t54
  sleep 30
done
echo "$(date +%H:%M) tput54 done" >> $R
