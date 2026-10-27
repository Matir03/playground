#!/bin/bash
# Where qprp2/bsnw12 widening effort goes by phase (2026-10-27, user). Widening starts: rp (from a child's fates+moves
# prefix: spawn variants; qprp2 0.5), rp1 (new: from a child's fates prefix: move variants), rest from the root.
# Each vs plain bsnw12 (rp 0.5), 64 pairs at 800:
#   rp03  rp 0.3      rp07  rp 0.7      mix   rp1 0.25 + rp 0.25      more  rp1 0.25 + rp 0.5      rp1o  rp1 0.5, rp 0
cd /home/matir/playground
while pgrep -x pick2.sh > /dev/null || pgrep -x pscreen.sh > /dev/null; do sleep 30; done
WATCH=phase.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/phase; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt
BSN="+bsn=1+tsso=1+bspk=100000+tsa=0.0135"
m() {  # name a-t1x seed
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:quickp:t1x=bp=inf+rl=2+$2$BSN:vprior=100:$G" \
    --b "pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2$BSN:vprior=100:$G" --pairs 64 --n1 800 --threads 32 --seed $3 --opening-turns 2 \
    --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  echo "$(date +%H:%M) $1 ($2) vs bsnw12: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m rp03 "rp=0.3" 4921
m rp07 "rp=0.7" 4922
m mix "rp1=0.25+rp=0.25" 4923
m more "rp1=0.25+rp=0.5" 4924
m rp1o "rp1=0.5+rp=0" 4925
echo "$(date +%H:%M) phase done" >> $R
