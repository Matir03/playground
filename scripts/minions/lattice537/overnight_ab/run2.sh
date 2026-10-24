#!/bin/bash
# Second queue: wider widening at equal time (c=4 won 0.648 vs (1,0.5)).
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/lattice537; O=$D/overnight_ab; N=$D/nets/gen660; BIN=$O/minions-engine
m() { local l=$1 a=$2 b=$3; shift 3
  $BIN steps-match --a "$a" --b "$b" --pairs 64 --threads 8 --seed ${SEED:-791001} "$@" > "$O/$l.log" 2>&1
  echo "$(date +%H:%M) $l: $(grep '^A score' "$O/$l.log" || tail -1 "$O/$l.log")" >> $O/results.txt; }
m pw_8_0.5_vs_4 "secs=2:pw=8/0.5:vprior=100:$N" "secs=2:pw=4/0.5:vprior=100:$N"
m pw_4_0.6_vs_4 "secs=2:pw=4/0.6:vprior=100:$N" "secs=2:pw=4/0.5:vprior=100:$N"
m pw_16_0.5_vs_4 "secs=2:pw=16/0.5:vprior=100:$N" "secs=2:pw=4/0.5:vprior=100:$N"
# at self-play's budget (800 visits, 8 in flight) rather than equal time
m pw_4_vs_1_n800 "pw=4/0.5:vprior=100:$N" "vprior=100:$N" --n1 800 --lattice-inflight 8
echo "$(date +%H:%M) run2 done" >> $O/results.txt
