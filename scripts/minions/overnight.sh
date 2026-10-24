#!/usr/bin/env bash
# Overnight supervisor: run the Minions cycle, relaunching it if it dies, until
# live/PAUSE exists. A failure that repeats fast (5 within an hour) stops it
# rather than churning. Log: data/models/minions/live/overnight.log
cd /home/matir/playground
LIVE=data/models/minions/live
LOG=$LIVE/overnight.log
fails=()
while [ ! -f $LIVE/PAUSE ]; do
  echo "=== $(date -Is) cycle start ===" >>$LOG
  scripts/minions-az-cycle.sh >>$LOG 2>&1
  rc=$?
  echo "=== $(date -Is) cycle exited rc=$rc ===" >>$LOG
  [ -f $LIVE/PAUSE ] && break
  now=$(date +%s)
  fails+=("$now")
  recent=0
  for t in "${fails[@]}"; do [ $((now - t)) -lt 3600 ] && recent=$((recent + 1)); done
  if [ $recent -ge 5 ]; then
    echo "=== $(date -Is) 5 failures within an hour; supervisor stopping ===" >>$LOG
    break
  fi
  sleep 60
done
