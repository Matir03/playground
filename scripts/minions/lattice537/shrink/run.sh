#!/bin/bash
# Shrinkage max backup in play (2026-10-25): tier-1 children enter the max as (n (1 - q) + n0 own) / (n + n0)
# (t1x shr=n0). The offline replay on the max16k trees (deep/analysis/backup_replay.py) found n0 2-4 kept the bias
# against the deep value ~flat across depth and width (plain max: +0.009 root / -0.016 depth 1; n0 2: -0.005 / +0.016)
# with equal or better correlation with the deep correction. gen1365 both seats, production search otherwise.
cd /home/matir/playground
while pgrep -x kidtgt.sh > /dev/null || pgrep -x cdfparam.sh > /dev/null; do sleep 30; done
WATCH=run.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/shrink; mkdir -p $O
BIN=./target-ts2/release/minions-engine; G=$D/nets/gen1365
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$2" --b "$3" --pairs $5 --n1 800 --threads 32 --seed $4 \
    --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log)" >> $O/results.txt; touch $O/$1.done
}
m shr2_vs_max pw=16/0.5:t1x=bp=inf,shr=2:vprior=100:$G pw=16/0.5:t1x=bp=inf:vprior=100:$G 4001 64
m shr4_vs_max pw=16/0.5:t1x=bp=inf,shr=4:vprior=100:$G pw=16/0.5:t1x=bp=inf:vprior=100:$G 4002 32
echo "$(date +%H:%M) done" >> $O/results.txt
