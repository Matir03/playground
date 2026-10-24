#!/bin/bash
# Keeps the steps cycle alive: if it exits without a STOP file, restart it
# (resumes at the right generation); give up after 3 restarts in 2 hours.
# Also flags a stall (no cycle.log progress for 30 min). Log: watchdog.log.
cd /home/matir/playground; D=data/models/minions/steps; L=$D/watchdog.log
echo "$(date '+%F %T') watchdog started (pid $$)" >> $L
restarts=(); stalled=0
while true; do
  sleep 60
  if ! ps -eo comm | grep -qx cycle.sh && [ ! -f $D/STOP ]; then
    sleep 30   # a hand-run switch script may be about to restart it
    ps -eo comm | grep -qx cycle.sh && continue
    [ -f $D/STOP ] && continue
    now=$(date +%s); keep=(); for t in "${restarts[@]}"; do [ $((now - t)) -lt 7200 ] && keep+=($t); done; restarts=("${keep[@]}")
    if [ ${#restarts[@]} -ge 3 ]; then
      echo "$(date '+%F %T') ALERT cycle down; 3 restarts in 2h already, not restarting" >> $L; sleep 1800; continue
    fi
    echo "$(date '+%F %T') RESTART cycle was down; last log: $(tail -1 $D/cycle.log | cut -c1-120)" >> $L
    $D/restart_cycle.sh >> $L 2>&1; restarts+=($now)
  fi
  age=$(( $(date +%s) - $(stat -c %Y $D/cycle.log) ))
  if [ $age -gt 1800 ] && ps -eo comm | grep -qx cycle.sh; then
    [ $stalled = 0 ] && echo "$(date '+%F %T') ALERT cycle.log unchanged for $((age/60)) min" >> $L; stalled=1
  else stalled=0; fi
done
