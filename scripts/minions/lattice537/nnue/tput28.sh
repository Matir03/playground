#!/bin/bash
# Fresh-lattice cost (2026-11-03: with take, ~11 tier-2 expansions per new turn; each tier-1 node starts its own
# lattice): reuse settings (widenings restarting from a child's partial turn) vs expansions per turn and t1 values.
# Throughput only (a search change -> strength later, user's call). take on, 3 sessions, 180 s each.
cd /home/matir/playground
sleep 5
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.nexp2
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
# tput28: production-shaped sanity of the recommended config (rooted phase 0.15 / 190 s, 300 s self-play, backfill 48, game log): no panic, records per turn vs current
i=0
for v in "rec|0.25|2|3|16" "cur|0.5|2|3|8"; do
  IFS='|' read -r tag rp rl ss inf <<< "$v"
  i=$((i + 1)); rm -rf $SP/lg_t28; log=$O/tput28_${i}_$tag.log
  timeout 1200 $BIN lattice-gen --out $SP/lg_t28 --onnx $G --secs 300 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.15 --rooted-secs 190 --t2-backfill 48 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight $inf --ramp-secs 60 --random-handicap \
    --lattice-sessions $ss --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p $rp --reuse-level $rl > $log 2>&1
  tot=$(grep 'self-play totals' $log); ex=$(echo "$tot" | grep -o '[0-9]* expansions' | cut -d' ' -f1); va=$(echo "$tot" | grep -o '[0-9]* values' | cut -d' ' -f1)
  echo "$(date +%H:%M) tput28 run $i $tag (reuse-p $rp level $rl): $(echo "$tot" | cut -c1-100) | expansions/value $(python3 -c "print(round($ex/max($va,1),2))") | $(grep "thread time:" $log | tail -1 | cut -c1-70) | $(grep "by lattice age" $log) | $(grep "new-turn descents" $log) | $(grep "dead-end backtracks" $log) | $(grep "  kills:" $log) | $(grep "expansions requested by descents" $log) | $(grep -o "t2 records[^,]*" $log | tail -1) | $(grep -c -i panic $log) panics | $(grep "180s:\|300s:\|490s:" $log | tail -1 | cut -c1-200)" >> $R
  rm -rf $SP/lg_t28
  sleep 60
done
echo "$(date +%H:%M) tput28 done" >> $R
