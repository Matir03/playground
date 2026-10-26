#!/bin/bash
# Why bsso (refutation-balance selection + PW widening) scored 0.457 vs qprp2 (2026-10-26, user: visits to the best
# child should lower its score and raise the others'). Found: (1) propagated distributions are so narrow that every
# non-leader's P(cross v*) is exactly 0 (113 of 114 root children), so selection is greedy on the max (c_puct 0);
# (2) with bs on, the pick is the best VALUE among children with >= 4 visits (played != most visited 70% of turns).
# Variants, 64 pairs at 800 visits vs qprp2, gen1365:
#   bssomv  bsso with the most-visited pick (bspk huge)                      -- isolates selection
#   bsn     each child N(q, ts_a/n + ts_b) from its own visits (bs_choose_visits), PW widening, most-visited pick
cd /home/matir/playground
while pgrep -x xchain.sh > /dev/null; do sleep 30; done
WATCH=bsn.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/bsn; BIN=$O/minions-engine; G=$D/nets/gen1365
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
m bssomv "bs=0.15+tsso=1+bspk=100000" 4701
m bsn "bsn=1+tsso=1+bspk=100000" 4702
echo "$(date +%H:%M) bsn done" >> $R
