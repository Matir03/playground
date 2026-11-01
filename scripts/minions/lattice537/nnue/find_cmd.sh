#!/bin/bash
# find_cmd.sh <subcommand> <argv substring>: pids of minions-engine* <subcommand> processes whose argv contains the
# substring (argv match from /proc, never the caller's shell).
for p in /proc/[0-9]*; do
  mapfile -d '' -t a < $p/cmdline 2>/dev/null || continue
  [[ "${a[0]##*/}" == minions-engine* && "${a[1]}" == "$1" ]] || continue
  printf '%s\n' "${a[@]}" | grep -q -- "$2" && echo ${p#/proc/}
done
