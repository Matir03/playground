#!/bin/bash
# Kills the deep-tree lattice-pick (by pid) if host-visible available memory drops under 3 GB.
O=$1
while :; do
  P=$(ps -eo pid,args | awk '$2 ~ /minions-engine$/ && $3 == "lattice-pick" {print $1}' | head -1)
  [ -z "$P" ] && { sleep 10; P=$(ps -eo pid,args | awk '$2 ~ /minions-engine$/ && $3 == "lattice-pick" {print $1}' | head -1); [ -z "$P" ] && exit 0; }
  A=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  if [ "$A" -lt 3000 ]; then echo "$(date +%T) memguard: avail ${A} MB, killing $P" >> $O/status; kill $P; exit 0; fi
  sleep 2
done
