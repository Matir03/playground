#!/bin/bash
# Are tier-2 priors useful? gen 660 both seats, gate settings (400 visits,
# c=4, uniform tier-1 prior), 64 pairs each.
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/lattice537; O=$D/t2prior_ab; N=$D/nets/gen660; BIN=$O/minions-engine
m() { local l=$1 a=$2 b=$3; shift 3
  $BIN steps-match --a "$a" --b "$b" --pairs 64 --n1 400 --threads 8 --seed 66001 "$@" > "$O/$l.log" 2>&1
  echo "$(date +%H:%M) $l: $(grep '^A score' "$O/$l.log" || tail -1 "$O/$l.log")" >> $O/results.txt; }
m t2uniform_vs_head "t2temp=inf:pw=4/0.5:vprior=100:$N" "pw=4/0.5:vprior=100:$N"
m t2value_vs_head "t2vprior=0.1:pw=4/0.5:vprior=100:$N" "pw=4/0.5:vprior=100:$N"
echo "$(date +%H:%M) done" >> $O/results.txt
