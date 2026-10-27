#!/bin/bash
# Value-based tier-2 prior (2026-10-26, user: large trees are not meant to train priors; can the prior come from
# values?). t1x t2vp=TAU: each variable's choices get log_softmax(v / TAU) over their expansion values instead of the
# net's prior logits. 32 pairs at 800 visits, gen1365:
#   (round 2, after vp03 0.469, vp10 0.359, vp30 0.297, t2K1vp 0.188)  vp01/vp02 qprp2 + t2vp vs qprp2; t2K1vp03
cd /home/matir/playground
while pgrep -x bsnw12_xy.sh > /dev/null; do sleep 30; done
WATCH=t2vp2.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2vp; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt
m() {  # name a-spec b-spec seed pairs
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a $2 --b $3 --pairs $5 --n1 800 --threads 32 --seed $4 --opening-turns 2 --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2"
m vp01 "$Q+t2vp=0.01:vprior=100:$G" "$Q:vprior=100:$G" 4811 32
m vp02 "$Q+t2vp=0.02:vprior=100:$G" "$Q:vprior=100:$G" 4812 32
m t2K1vp03 "pw=16/0.5:t1x=bp=inf+t2vp=0.03:vprior=100:$D/xchain/hyb/t2K1" "pw=16/0.5:t1x=bp=inf:vprior=100:$G" 4813 32
echo "$(date +%H:%M) t2vp2 done" >> $R
