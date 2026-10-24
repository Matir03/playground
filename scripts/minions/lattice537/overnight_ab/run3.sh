#!/bin/bash
# Third queue: c=2 vs c=4 at self-play's budget; true vs raw at more visits.
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/lattice537; O=$D/overnight_ab; N=$D/nets/gen660; BIN=$O/minions-engine
m() { local l=$1 a=$2 b=$3; shift 3
  $BIN steps-match --a "$a" --b "$b" --pairs 64 --threads 8 --seed ${SEED:-791001} "$@" > "$O/$l.log" 2>&1
  echo "$(date +%H:%M) $l: $(grep '^A score' "$O/$l.log" || tail -1 "$O/$l.log")" >> $O/results.txt; }
g=$(ls $D/nets | sed -n 's/^gen\([0-9]*\)raw$/\1/p' | sort -n | while read x; do [ -f $D/nets/gen$x/AVG ] && echo $x; done | tail -1)
m true_vs_raw_${g}_n400 "vprior=100:$D/nets/gen$g" "vprior=100:$D/nets/gen${g}raw" --n1 400
m pw_4_vs_2_n800 "pw=4/0.5:vprior=100:$N" "pw=2/0.5:vprior=100:$N" --n1 800 --lattice-inflight 8
echo "$(date +%H:%M) run3 done" >> $O/results.txt
