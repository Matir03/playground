#!/bin/bash
# bsnw12 beat qprp2 0.570 +- 0.044 (2026-10-26; sd 0.073 0.453, 0.20 0.430). Replicate on new seeds and map the peak:
#   bsnw12r  sd 0.12 again (new seed, 128 games)   bsnw09  sd 0.09 (tsa 0.0072)   bsnw15  sd 0.15 (tsa 0.0216)
cd /home/matir/playground
while pgrep -x bsnw.sh > /dev/null; do sleep 30; done
WATCH=bsnw2.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/bsnw; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$D/bsn/results.txt
BASE="quickp:t1x=bp=inf+rp=0.5+rl=2:"
m() {  # name t1x-extra seed
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+$2:vprior=100:$G \
    --b pw=16/0.5:${BASE}vprior=100:$G --pairs 64 --n1 800 --threads 32 --seed $3 --opening-turns 2 --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1
  grep -q '^A score' $O/$1.log && touch $O/$1.done
  echo "$(date +%H:%M) $1 vs qprp2 (equal visits): $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m bsnw12r "bsn=1+tsso=1+bspk=100000+tsa=0.0135" 4721
m bsnw09 "bsn=1+tsso=1+bspk=100000+tsa=0.0072" 4722
m bsnw15 "bsn=1+tsso=1+bspk=100000+tsa=0.0216" 4723
echo "$(date +%H:%M) bsnw2 done" >> $R
