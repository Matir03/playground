#!/bin/bash
# Restart the steps cycle after it stopped (STOP file, crash, WSL restart):
# resumes at the generation after the last one whose self-play finished,
# lagged training (LAG=1) picks up the untrained one.
cd /home/matir/playground
D=data/models/minions/steps
if ps -eo comm | grep -qx cycle.sh; then echo "cycle already running"; exit 1; fi
rm -f $D/STOP
last=$(grep "^=== gen [0-9]*: selfplay" $D/cycle.log | tail -1 | awk '{print $3}' | tr -d :)
if ls $D/data/gen$last/chunk_*.bin > /dev/null 2>&1 && grep -q "^=== gen $last: selfplay" $D/cycle.log \
   && [ -n "$(awk -v g="=== gen $last: selfplay" 'index($0,g)==1{f=1;next} f && /^done:/{print; exit}' $D/cycle.log)" ]; then
  start=$((last + 1))
else
  start=$last   # its self-play did not finish: redo it
fi
source scripts/ort-env.sh > /dev/null
echo "$(date +%T) restarting at gen $start" | tee -a $D/restart.log
START=$start LAG=1 OPENING_MAX=${OPENING_MAX:-0} MOVE_SECS=${MOVE_SECS:-1} RECORD_ALPHA=${RECORD_ALPHA:-0} setsid nohup $D/run_cycle.sh >> $D/cycle.log 2>&1 < /dev/null &
