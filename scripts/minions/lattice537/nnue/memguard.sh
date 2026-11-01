#!/bin/bash
# Memory guard (2026-11-01, after two near-OOM matches: 29 GB on a 29 GB host risks a WSL crash). Every 10 s: if
# MemAvailable < 2.5 GB, SIGKILL the largest minions-engine process and log it to results.txt (chunked_match then
# retries the chunk or gives up; queue scripts move on).
R=/home/matir/playground/data/models/minions/lattice537/nnue8/results.txt
while true; do
  avail=$(awk '/^MemAvailable/ {print $2}' /proc/meminfo)
  if [ "$avail" -lt 2621440 ]; then
    read pid rss args <<< "$(ps -eo pid=,rss=,args= --sort=-rss | grep -m1 'minions-engine')"
    if [ -n "$pid" ]; then
      kill -9 "$pid"
      echo "$(date +%H:%M) memguard: MemAvailable $((avail / 1024)) MB, killed pid $pid ($((rss / 1048576)) GB): $(echo $args | cut -c1-160)" >> $R
      sleep 20
    fi
  fi
  sleep 10
done
