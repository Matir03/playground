#!/bin/bash
# Fresh-lattice cost (2026-11-03: with take, ~11 tier-2 expansions per new turn; each tier-1 node starts its own
# lattice): reuse settings (widenings restarting from a child's partial turn) vs expansions per turn and t1 values.
# Throughput only (a search change -> strength later, user's call). take on, 3 sessions, 180 s each.
cd /home/matir/playground
while pgrep -x tput29.sh > /dev/null; do sleep 15; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.nexp2
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
# tput30 (rewritten 01:05, user: batches should never wait -- pick a size successive waves always fill): the runner waits up
# to LATTICE_WAIT_US (1500) for LATTICE_MIN_ROWS (1024) rows; calls average ~169 rows, so nearly every call waits the full
# 1.5 ms (sessions ~61% busy = 3 ms call / (3 + 1.5)). Sweep min rows 1024 (default) / 256 / 128 and no wait, ABBA.
i=0
for v in "mr1024|0.25|2|3|16|16|1500|1024" "mr256|0.25|2|3|16|16|1500|256" "mr128|0.25|2|3|16|16|1500|128" "wt0|0.25|2|3|16|16|0|1024" "wt0|0.25|2|3|16|16|0|1024" "mr128|0.25|2|3|16|16|1500|128" "mr256|0.25|2|3|16|16|1500|256" "mr1024|0.25|2|3|16|16|1500|1024"; do
  IFS='|' read -r tag rp rl ss inf wk wt mr <<< "$v"
  i=$((i + 1)); rm -rf $SP/lg_t30; log=$O/tput30_${i}_$tag.log
  LATTICE_WAIT_US=$wt LATTICE_MIN_ROWS=$mr timeout 600 $BIN lattice-gen --out $SP/lg_t30 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers $wk --games 16 --inflight $inf --ramp-secs 60 --random-handicap \
    --lattice-sessions $ss --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p $rp --reuse-level $rl > $log 2>&1
  tot=$(grep 'self-play totals' $log); ex=$(echo "$tot" | grep -o '[0-9]* expansions' | cut -d' ' -f1); va=$(echo "$tot" | grep -o '[0-9]* values' | cut -d' ' -f1)
  echo "$(date +%H:%M) tput30 run $i $tag (reuse-p $rp level $rl): $(echo "$tot" | cut -c1-100) | expansions/value $(python3 -c "print(round($ex/max($va,1),2))") | $(grep "thread time:" $log | tail -1 | cut -c1-70) | $(grep "by lattice age" $log) | $(grep "new-turn descents" $log) | $(grep "dead-end backtracks" $log) | $(grep "  kills:" $log) | $(grep "expansions requested by descents" $log) | $(grep -a "^runner:" $log | tail -1 | cut -c1-200)" >> $R
  rm -rf $SP/lg_t30
  sleep 60
done
echo "$(date +%H:%M) tput30 done" >> $R
