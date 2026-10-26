#!/bin/bash
# Propagated-median node values (2026-10-26; t1x bsd/bsval): PUCT and PW as qprp2, but an inner node's value is the
# median of its propagated distribution (leaves logit-normal sd 0.15, product rule, best-of-m widening pseudo-node)
# instead of its best child's (max backup). Offline (backup_replay.py) bsmed:0.15:64:8 was less biased one ply down
# than max and had lower RMSE vs the 16k references. 64 pairs each at 800 visits vs qprp2, gen1365: m 64, m 0.
cd /home/matir/playground
while pgrep -x xchain.sh > /dev/null; do sleep 30; done
WATCH=bsval.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/bsval; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt
BASE="quickp:t1x=bp=inf+rp=0.5+rl=2:"
m() {  # name t1x-extra seed
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+$2:vprior=100:$G \
    --b pw=16/0.5:${BASE}vprior=100:$G --pairs 64 --n1 800 --threads 32 --seed $3 --opening-turns 2 --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1
  grep -q '^A score' $O/$1.log && touch $O/$1.done
  echo "$(date +%H:%M) $1 vs qprp2 (equal visits): $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m bsval64 "bsd=0.15+bsval=1+bsm=64" 4701
m bsval0 "bsd=0.15+bsval=1+bsm=0" 4702
echo "$(date +%H:%M) bsval done" >> $R
