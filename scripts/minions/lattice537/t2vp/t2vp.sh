#!/bin/bash
# Value-based tier-2 prior (2026-10-26, user: large trees are not meant to train priors; can the prior come from
# values?). t1x t2vp=TAU: each variable's choices get log_softmax(v / TAU) over their expansion values instead of the
# net's prior logits. 32 pairs at 800 visits, gen1365:
#   vp03/vp10/vp30   qprp2 + t2vp vs qprp2
#   t2K1vp           gen1365 with K1's (large-tree-broken) tier2 + t2vp=0.1 vs gen1365, plain specs as xhyb (t2K1 alone 0.117)
cd /home/matir/playground
while pgrep -x xscreen.sh > /dev/null; do sleep 30; done
WATCH=t2vp.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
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
m vp03 "$Q+t2vp=0.03:vprior=100:$G" "$Q:vprior=100:$G" 4801 32
m vp10 "$Q+t2vp=0.1:vprior=100:$G" "$Q:vprior=100:$G" 4802 32
m vp30 "$Q+t2vp=0.3:vprior=100:$G" "$Q:vprior=100:$G" 4803 32
m t2K1vp "pw=16/0.5:t1x=bp=inf+t2vp=0.1:vprior=100:$D/xchain/hyb/t2K1" "pw=16/0.5:t1x=bp=inf:vprior=100:$G" 4804 32
echo "$(date +%H:%M) t2vp done" >> $R
