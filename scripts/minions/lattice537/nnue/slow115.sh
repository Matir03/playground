#!/bin/bash
# slow115: the hang112 slow position (6400 p16, ramp R12 max 256) searched alone via lattice-pick, in flight 256 (ramp) vs 16: time and
# slow-search progress (STEPS_SLOW_TURN_SECS 30); 15-minute cap each. Then a gdb stack sample if still running at 120 s.
cd /home/matir/playground
while pgrep -x night114.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; H=$O/hang112
for cfg in "256 +ifr=12" "16 -"; do
  set -- $cfg; inf=$1; x=$2; [ "$x" = - ] && x=""
  P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1$x:vprior=100:$G"
  log=$H/slow115_if$inf.log; t0=$(date +%s)
  STEPS_SLOW_TURN_SECS=30 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 900 $O/minions-engine.diag lattice-pick --spec "$P" --positions $H/slow_596046_0.bin \
    --count 1 --n1 6400 --inflight $inf --checkpoints 6400 --threads 1 --out $H/slow115_if$inf.jsonl > $log 2>&1 &
  pid=$!; sleep 120
  if kill -0 $pid 2>/dev/null; then e=$(pgrep -P $pid | head -1); timeout 60 gdb -p ${e:-$pid} -batch -ex "thread apply all bt 12" 2>/dev/null | grep -E "^#[0-9]+ " | grep minions_engine | sort | uniq -c | sort -rn | head -12 > $log.stacks; fi
  wait $pid; ec=$?
  echo "$(date +%H:%M) slow115 in flight $inf$x: exit $ec after $(( $(date +%s) - t0 )) s | $(grep -c 'slow search' $log) slow lines | last: $(grep 'slow search' $log | tail -1 | cut -c1-160)" >> $R
done
echo "$(date +%H:%M) slow115 done" >> $R
