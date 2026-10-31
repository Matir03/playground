#!/bin/bash
# gen_pause.sh stop|cont: SIGSTOP / SIGCONT the nnue8 data generator (an rw-value process with --dump), matched by argv[0]
# basename + argv[1] (never by command text, which would match the caller's own shell).
for p in /proc/[0-9]*; do
  mapfile -d '' -t a < $p/cmdline 2>/dev/null || continue
  [[ "${a[0]##*/}" == minions-engine* && "${a[1]}" == rw-value ]] || continue
  printf '%s\n' "${a[@]}" | grep -qx -- --dump || continue
  kill -${1^^} ${p#/proc/} && echo "$1 ${p#/proc/}"
done
