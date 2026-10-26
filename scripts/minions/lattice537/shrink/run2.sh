#!/bin/bash
# The asymptotically consistent shrinkage in play (2026-10-25, user): children shrink toward the established max (the
# plain max over children with >= 4 visits, else the own net value) with n0 = 1 + 0.5 ln(1 + k) (t1x shr=1,shrk=0.5,
# shrm=4). Replay: bias vs the deep value -0.014 root / +0.015 depth 1, RMSE ~0.065 vs plain max ~0.10.
cd /home/matir/playground
while pgrep -fx "/bin/bash scripts/minions/lattice537/shrink/run.sh" > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/shrink
BIN=$O/minions-engine2; G=$D/nets/gen1365
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$2" --b "$3" --pairs $5 --n1 800 --threads 32 --seed $4 \
    --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log)" >> $O/results.txt; touch $O/$1.done
}
P=pw=16/0.5:t1x=bp=inf
m shmax_vs_max $P,shr=1,shrk=0.5,shrm=4:vprior=100:$G $P:vprior=100:$G 4014 64
echo "$(date +%H:%M) run2 done" >> $O/results.txt
