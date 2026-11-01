#!/bin/bash
# find_py.sh <argv substring>: pids of python processes whose argv contains the substring (from /proc; argv[0] must
# be a python binary, so the caller's shell never matches).
for p in /proc/[0-9]*; do
  mapfile -d '' -t a < $p/cmdline 2>/dev/null || continue
  [[ "${a[0]##*/}" == python* ]] || continue
  printf '%s\n' "${a[@]}" | grep -q -- "$1" && echo ${p#/proc/}
done
