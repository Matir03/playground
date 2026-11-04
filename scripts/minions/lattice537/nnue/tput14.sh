#!/bin/bash
# Fresh-lattice cost (2026-11-03: with take, ~11 tier-2 expansions per new turn; each tier-1 node starts its own
# lattice): reuse settings (widenings restarting from a child's partial turn) vs expansions per turn and t1 values.
# Throughput only (a search change -> strength later, user's call). take on, 3 sessions, 180 s each.
cd /home/matir/playground
while pgrep -x tput13.sh > /dev/null; do sleep 15; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.take
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
# tput14: repeats of tput14 (single runs: rp0.25 rl2 1.536M, rp0.5 rl3 1.533M vs rp0.5 rl2 1.406/1.393M, rp0 1.404M)
i=0
for v in "rp025rl2|0.25|2" "rp05rl2|0.5|2" "rp05rl3|0.5|3" "rp025rl3|0.25|3" "rp025rl2|0.25|2" "rp05rl2|0.5|2" "rp05rl3|0.5|3" "rp025rl3|0.25|3"; do
  IFS='|' read -r tag rp rl <<< "$v"
  i=$((i + 1)); rm -rf $SP/lg_t14; log=$O/tput14_${i}_$tag.log
  timeout 600 $BIN lattice-gen --out $SP/lg_t14 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap \
    --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p $rp --reuse-level $rl > $log 2>&1
  tot=$(grep 'self-play totals' $log); ex=$(echo "$tot" | grep -o '[0-9]* expansions' | cut -d' ' -f1); va=$(echo "$tot" | grep -o '[0-9]* values' | cut -d' ' -f1)
  echo "$(date +%H:%M) tput14 run $i $tag (reuse-p $rp level $rl): $(echo "$tot" | cut -c1-100) | expansions/value $(python3 -c "print(round($ex/max($va,1),2))") | $(grep 'thread time:' $log | tail -1 | cut -c1-70)" >> $R
  rm -rf $SP/lg_t14
  sleep 60
done
echo "$(date +%H:%M) tput14 done" >> $R
