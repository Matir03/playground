#!/bin/bash
# board10 cycle watchdog (2026-11-10): exits (re-invoking the agent) when the cycle is gone, when the GPU has been idle
# with no engine or learner for IDLE_MIN minutes while it runs (a hang), or after HEARTBEAT seconds with a status line.
HEARTBEAT=${HEARTBEAT:-3600}; IDLE_MIN=${IDLE_MIN:-10}; start=$(date +%s); idle=0
while true; do
  if ! ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; then
    echo "$(date +%H:%M) board10 watch: cycle not running"; tail -3 /home/matir/playground/data/models/minions/board10/cycle.log; exit 0
  fi
  util=$(nvidia-smi.exe --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
  if [ "${util:-0}" -lt 3 ] && ! pgrep -x minions-engine > /dev/null && ! ps -eo args | grep -q "^python/.venv/bin/python python/minions_lattice_learner"; then
    idle=$((idle + 1))
  else
    idle=0
  fi
  [ $idle -ge $IDLE_MIN ] && { echo "$(date +%H:%M) board10 watch: GPU idle, no engine/learner for $IDLE_MIN min -- possible hang"; exit 0; }
  [ $(( $(date +%s) - start )) -ge $HEARTBEAT ] && { echo "$(date +%H:%M) board10 watch heartbeat: GPU ${util}%; $(tail -1 /home/matir/playground/data/models/minions/board10/cycle.log)"; exit 0; }
  sleep 60
done
