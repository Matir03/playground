#!/bin/bash
# Fresh-lattice cost (2026-11-03: with take, ~11 tier-2 expansions per new turn; each tier-1 node starts its own
# lattice): reuse settings (widenings restarting from a child's partial turn) vs expansions per turn and t1 values.
# Throughput only (a search change -> strength later, user's call). take on, 3 sessions, 180 s each.
cd /home/matir/playground
while pgrep -x tput32.sh > /dev/null; do sleep 15; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.nk
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
# tput33: necro_kill memo (LATTICE_NK_MEMO, prof31: necro_kill 7.8% of CPU) on vs off at pipe 256, and pipe 192 / 320
# with the memo (tput30: 256 +11%; tput33: 384/512 mostly cap-fire), mirrored ABBA.
i=0
for v in "p256nk1|1|256|1" "p256nk0|1|256|0" "p192nk1|1|192|1" "p320nk1|1|320|1" "p320nk1|1|320|1" "p192nk1|1|192|1" "p256nk0|1|256|0" "p256nk1|1|256|1"; do
  IFS='|' read -r tag pipe prow nk <<< "$v"; wt=1500; mr=1024; rp=0.25; rl=2; ss=3; inf=16; wk=16
  i=$((i + 1)); rm -rf $SP/lg_t33; log=$O/tput33_${i}_$tag.log
  LATTICE_NK_MEMO=$nk LATTICE_PIPE=$pipe LATTICE_PIPE_ROWS=$prow LATTICE_WAIT_US=$wt LATTICE_MIN_ROWS=$mr timeout 600 $BIN lattice-gen --out $SP/lg_t33 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers $wk --games 16 --inflight $inf --ramp-secs 60 --random-handicap \
    --lattice-sessions $ss --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p $rp --reuse-level $rl > $log 2>&1
  tot=$(grep 'self-play totals' $log); ex=$(echo "$tot" | grep -o '[0-9]* expansions' | cut -d' ' -f1); va=$(echo "$tot" | grep -o '[0-9]* values' | cut -d' ' -f1)
  echo "$(date +%H:%M) tput33 run $i $tag (reuse-p $rp level $rl): $(echo "$tot" | cut -c1-100) | expansions/value $(python3 -c "print(round($ex/max($va,1),2))") | $(grep "thread time:" $log | tail -1 | cut -c1-70) | $(grep "by lattice age" $log) | $(grep "new-turn descents" $log) | $(grep "dead-end backtracks" $log) | $(grep "  kills:" $log) | $(grep "necro_kill memo" $log) | $(grep -a "^runner:" $log | tail -1 | cut -c1-200) | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call, busy [0-9]*%\|pipe fires.*' | tr '\n' ' ')" >> $R
  rm -rf $SP/lg_t33
  sleep 60
done
echo "$(date +%H:%M) tput33 done" >> $R
