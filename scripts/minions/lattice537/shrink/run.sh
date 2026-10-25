#!/bin/bash
# Shrinkage max backup in play (2026-10-25): tier-1 children enter the max as (n (1 - q) + n0 own) / (n + n0)
# (t1x shr=n0). The offline replay on the max16k trees (deep/analysis/backup_replay.py) found n0 2-4 kept the bias
# against the deep value ~flat across depth and width (plain max: +0.009 root / -0.016 depth 1; n0 2: -0.005 / +0.016)
# with equal or better correlation with the deep correction; replay 2: n0 1 everywhere, or 2 at the root and 1 below
# (dshr), flattest (+-0.007) and lowest RMSE. gen1365 both seats, production search otherwise.
cd /home/matir/playground
while pgrep -x kidtgt.sh > /dev/null || pgrep -x cdfparam.sh > /dev/null; do sleep 30; done
WATCH=run.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/shrink; mkdir -p $O
BIN=$O/minions-engine; G=$D/nets/gen1365  # a frozen copy (target-ts2 gets rebuilt)
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$2" --b "$3" --pairs $5 --n1 800 --threads 32 --seed $4 \
    --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log)" >> $O/results.txt; touch $O/$1.done
}
P=pw=16/0.5:t1x=bp=inf
m shr1_vs_max $P,shr=1:vprior=100:$G $P:vprior=100:$G 4011 64
m shr2d1_vs_max $P,shr=2,dshr=1:vprior=100:$G $P:vprior=100:$G 4012 64
m shr2_vs_max $P,shr=2:vprior=100:$G $P:vprior=100:$G 4013 32
echo "$(date +%H:%M) done" >> $O/results.txt
