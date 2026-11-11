#!/bin/bash
# late2 (2026-11-11): late1 hung in the unbounded SAT fallback (CaDiCaL 25+ min per call on random-20-turn 10x10 positions). With the
# conflict cap (SAT_CONFLICTS, default 50000; Unknown -> PUCT pick) in bin/minions-engine.satcap: after gen 14 (STOP), the late-start
# greedy evals (--opening-turns 20) for gen 0 (random baseline), 12, 13; if none hangs, installs the binary for the cycle (old one kept
# as minions-engine.pre-satcap), turns LATE_EVAL on, restarts.
cd /home/matir/playground
D=data/models/minions/board10; R=$D/cal/late1.txt
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 20; done
source scripts/ort-env.sh > /dev/null
eval "$(grep '^export' scripts/minions/board10/start_cycle.sh)"
export MINIONS_N=10
# slow / capped SAT calls dumped for offline replay (sat.rs tests::sat_replay)
export SAT_DUMP=$D/cal/sat_dump.jsonl SAT_SLOW_SECS=2
S7=scripts/minions/lattice537; VP="$PW_SPEC"vprior=100:
ok=1
for g in 0 12 13; do
  t=$(date +%s)
  MATCH_LOCKS=gpu_match.lock timeout 1800 python3 $S7/chunked_match.py $D/bin/minions-engine.satcap steps-match --a $VP$D/nets/gen$g --b greedy \
    --pairs 16 --n1 800 --threads 16 --seed $((g * 1000 + 7)) --opening-turns 20 --even-bid \
    --game-log $D/explorer/eval${g}_greedy_late.jsonl > $D/explorer/eval${g}_greedy_late.log 2>&1
  st=$?
  [ $st = 124 ] && ok=0
  echo "$(date +%T) [satcap] gen $g vs greedy from turn 20: $(grep '^A score' $D/explorer/eval${g}_greedy_late.log || echo "status $st: $(tail -1 $D/explorer/eval${g}_greedy_late.log)") in $(( $(date +%s) - t ))s" >> $R
done
if [ $ok = 1 ]; then
  cp $D/bin/minions-engine $D/bin/minions-engine.pre-satcap
  cp $D/bin/minions-engine.satcap $D/bin/minions-engine
  grep -q '^export LATE_EVAL=' scripts/minions/board10/start_cycle.sh || sed -i 's/^export N1=\${N1:-200}$/export N1=${N1:-200}\n# 2026-11-11: late-start greedy eval on (needs the SAT conflict cap, bin since late2)\nexport LATE_EVAL=${LATE_EVAL:-1}/' scripts/minions/board10/start_cycle.sh
  echo "$(date +%T) installed the satcap binary, LATE_EVAL on" >> $R
else
  echo "$(date +%T) a late eval timed out: binary NOT installed, LATE_EVAL stays off" >> $R
fi
rm -f $D/STOP
echo "=== resume after late2 ($(date '+%m-%d %T'))" >> $D/cycle.log
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
