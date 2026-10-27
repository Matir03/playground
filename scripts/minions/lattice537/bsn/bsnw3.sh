#!/bin/bash
# bsnw12 decisive run (2026-10-26, user: "isn't bsnw12 better?"): 0.570 then 0.461 (pooled 0.516 +- 0.031 over 256). 256 pairs,
# new seed; pooled over 768 games the SE is ~0.018.
cd /home/matir/playground
true
WATCH=bsnw3.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/bsnw; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$D/bsn/results.txt
BASE="quickp:t1x=bp=inf+rp=0.5+rl=2:"
m() {  # name t1x-extra seed
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+$2:vprior=100:$G \
    --b pw=16/0.5:${BASE}vprior=100:$G --pairs 256 --n1 800 --threads 32 --seed $3 --opening-turns 2 --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1
  grep -q '^A score' $O/$1.log && touch $O/$1.done
  echo "$(date +%H:%M) $1 vs qprp2 (equal visits): $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m bsnw12big "bsn=1+tsso=1+bspk=100000+tsa=0.0135" 4731
echo "$(date +%H:%M) bsnw3 done" >> $R
