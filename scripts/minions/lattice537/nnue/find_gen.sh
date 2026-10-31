#!/bin/bash
# find_gen.sh <dump file substring>: pids of rw-value processes dumping to it (argv match, never the caller's shell).
for p in /proc/[0-9]*; do
  mapfile -d '' -t a < $p/cmdline 2>/dev/null || continue
  [[ "${a[0]##*/}" == minions-engine* && "${a[1]}" == rw-value ]] || continue
  printf '%s\n' "${a[@]}" | grep -q -- "$1" && echo ${p#/proc/}
done
