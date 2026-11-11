#!/bin/bash
# satcap4 (2026-11-11): satcap4 got 0 dumps (the stuck calls never return, time cap or not). Same run, 8 min, with the in-flight watchdog dump (calls still running after 2 s) and a gdb stack snapshot at 5 min.
# eval (where both hangs happened) on bin/minions-engine.satcap with SAT_SECS=10 (time cap via CaDiCaL's terminate callback; the
# conflict cap never fired) and SAT_DUMP, for at most 15 min; the capped calls' turn starts + fixes land in cal/sat_dump4.jsonl.
# Then restarts the cycle (binary unchanged, LATE_EVAL off).
cd /home/matir/playground
D=data/models/minions/board10; R=$D/cal/late1.txt
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 20; done
source scripts/ort-env.sh > /dev/null
eval "$(grep '^export' scripts/minions/board10/start_cycle.sh)"
export MINIONS_N=10 SAT_SECS=10 SAT_SLOW_SECS=2 SAT_DUMP=$D/cal/sat_dump4.jsonl
S7=scripts/minions/lattice537; VP="$PW_SPEC"vprior=100:
t=$(date +%s)
( sleep 300; p=$(ps -eo pid,args | grep "bin/minions-engine.satcap steps-match" | grep -v grep | awk '{print $1}' | head -1); [ -n "$p" ] && timeout 100 gdb -p $p -batch -ex "set pagination off" -ex "thread apply all bt 20" > $D/cal/satcap4_stacks.txt 2>&1 ) &
MATCH_LOCKS=gpu_match.lock timeout 480 python3 $S7/chunked_match.py $D/bin/minions-engine.satcap steps-match --a $VP$D/nets/gen0 --b greedy \
  --pairs 16 --n1 800 --threads 16 --seed 7 --opening-turns 20 --even-bid \
  --game-log $D/explorer/eval0_greedy_late4.jsonl > $D/explorer/eval0_greedy_late4.log 2>&1
st=$?
for p in $(ps -eo pid,args | grep "bin/minions-engine.satcap steps-match" | grep -v grep | awk "{print \$1}"); do kill $p; done
echo "$(date +%T) [satcap4] gen 0 vs greedy from turn 20 (SAT_SECS 10): status $st in $(( $(date +%s) - t ))s; $(grep '^A score' $D/explorer/eval0_greedy_late4.log); $(wc -l < $D/cal/sat_dump4.jsonl 2>/dev/null) dumped calls" >> $R
rm -f $D/STOP
echo "=== resume after satcap4 ($(date '+%m-%d %T'))" >> $D/cycle.log
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
