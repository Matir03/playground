#!/bin/bash
# Overnight 2026-10-26/27 (user): (1) bsnw12 with a bar for playing a higher-rated turn than the most visited (t1x pkm=m
# filtered max over children with >= m visits; pkd=delta: only if it beats the most visited by delta), each vs plain
# bsnw12, 64 pairs; (2) how strength scales with visits: bsnw12 400 vs 800, 1600 vs 800, 3200 vs 1600, 32 pairs.
cd /home/matir/playground
while pgrep -x pscreen.sh > /dev/null; do sleep 30; done
WATCH=pick2.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/pick2; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+bsn=1+tsso=1+bspk=100000+tsa=0.0135"
m() {  # name a-extra seed pairs n1 n1b
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a $B$2:vprior=100:$G --b $B:vprior=100:$G --pairs $4 --n1 $5 --n1-b $6 \
    --threads 32 --seed $3 --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  echo "$(date +%H:%M) $1 (A $5 visits, B $6) vs bsnw12: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m pk16 "+pkm=16" 4901 64 800 800
m pk16d02 "+pkm=16+pkd=0.02" 4902 64 800 800
m pk16d05 "+pkm=16+pkd=0.05" 4903 64 800 800
m pk32d02 "+pkm=32+pkd=0.02" 4904 64 800 800
m v400 "" 4911 32 400 800
m v1600 "" 4912 32 1600 800
m v3200 "" 4913 32 3200 1600
echo "$(date +%H:%M) pick2 done" >> $R
