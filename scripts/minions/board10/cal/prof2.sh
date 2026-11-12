#!/bin/bash
# prof2 (2026-11-12): verifies the follow query that excludes dead kids (LATTICE_FOLLOW_EXCLUDE) on the same gen 0 late match, with stack samples (cal/prof2_stacks.txt).
# eval (where both hangs happened) on bin/minions-engine.diag with SAT_SECS=10 (time cap via CaDiCaL's terminate callback; the
# conflict cap never fired) and SAT_DUMP, for at most 15 min; the capped calls' turn starts + fixes land in cal/sat_dump_p2.jsonl.
# Then restarts the cycle (binary unchanged, LATE_EVAL off).
cd /home/matir/playground
D=data/models/minions/board10; R=$D/cal/late1.txt
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 20; done
source scripts/ort-env.sh > /dev/null
eval "$(grep '^export' scripts/minions/board10/start_cycle.sh)"
export MINIONS_N=10 SAT_SECS=10 SAT_SLOW_SECS=2 SAT_DUMP=$D/cal/sat_dump_p2.jsonl T1_ROOT_STUCK=$D/cal/root_stuck_p2.jsonl STEPS_SLOW_TURN_SECS=30
S7=scripts/minions/lattice537; VP="$PW_SPEC"vprior=100:
t=$(date +%s)

(sleep 100; for k in $(seq 1 28); do for p in $(ps -eo pid,args | grep "bin/minions-engine.diag steps-match" | grep -v grep | awk '{print $1}'); do echo "=== sample $k pid $p $(date +%T)"; timeout 25 gdb -p $p -batch -ex "set pagination off" -ex "thread apply all bt 28" 2>/dev/null | grep -E "^(#|Thread)"; done; sleep 8; done > $D/cal/prof2_stacks.txt 2>&1) &
MATCH_LOCKS=gpu_match.lock timeout 360 python3 $S7/chunked_match.py $D/bin/minions-engine.diag steps-match --a $VP$D/nets/gen0 --b greedy \
  --pairs 16 --n1 800 --threads 16 --seed 7 --opening-turns 20 --even-bid \
  --game-log $D/explorer/eval0_greedy_prof2.jsonl > $D/explorer/eval0_greedy_prof2.log 2>&1
st=$?
for p in $(ps -eo pid,args | grep "bin/minions-engine.diag steps-match" | grep -v grep | awk "{print \$1}"); do kill $p; done
echo "$(date +%T) [prof2] gen 0 vs greedy from turn 20 (SAT_SECS 10): status $st in $(( $(date +%s) - t ))s; $(grep '^A score' $D/explorer/eval0_greedy_prof2.log); $(wc -l < $D/cal/sat_dump_p2.jsonl 2>/dev/null) dumped calls" >> $R
rm -f $D/STOP
echo "=== resume after prof2 ($(date '+%m-%d %T'))" >> $D/cycle.log
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
