#!/bin/bash
# Overnight experiment queue (2026-10-11), beside the training cycle; gen 660
# both sides unless noted; 64 pairs each, 8 threads (memory).
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/lattice537; O=$D/overnight_ab; N=$D/nets/gen660; BIN=$O/minions-engine
m() { # m <label> <a> <b> [extra flags]
  local l=$1 a=$2 b=$3; shift 3
  $BIN steps-match --a "$a" --b "$b" --pairs 64 --threads 8 --seed ${SEED:-791001} "$@" > "$O/$l.log" 2>&1
  echo "$(date +%H:%M) $l: $(grep '^A score' "$O/$l.log" || tail -1 "$O/$l.log")" >> $O/results.txt
}
# 1. Widening schedule at equal time (2 s a turn, 16 in flight) vs (1, 0.5).
m pw_4_0.5 "secs=2:pw=4,0.5:vprior=100:$N" "secs=2:vprior=100:$N"
m pw_2_0.6 "secs=2:pw=2,0.6:vprior=100:$N" "secs=2:vprior=100:$N"
m pw_3_0.5 "secs=2:pw=3,0.5:vprior=100:$N" "secs=2:vprior=100:$N"
SEED=791777 m pw_2_0.5_rep "secs=2:pw=2,0.5:vprior=100:$N" "secs=2:vprior=100:$N"
# 2. Search quality at equal visits (800): 64 / 128 in flight vs 16.
m inflight64_vs16 "vprior=100:$N" "vprior=100:$N" --n1 800 --lattice-inflight 64 --lattice-inflight-b 16
m inflight128_vs16 "vprior=100:$N" "vprior=100:$N" --n1 800 --lattice-inflight 128 --lattice-inflight-b 16
# 3. True (weight-averaged) vs raw net of the same generation, newest pair.
g=$(ls $D/nets | sed -n 's/^gen\([0-9]*\)raw$/\1/p' | sort -n | while read x; do [ -f $D/nets/gen$x/AVG ] && echo $x; done | tail -1)
[ -n "$g" ] && m true_vs_raw_$g "vprior=100:$D/nets/gen$g" "vprior=100:$D/nets/gen${g}raw" --n1 100
echo "$(date +%H:%M) done" >> $O/results.txt
