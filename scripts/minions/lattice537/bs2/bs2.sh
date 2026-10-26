#!/bin/bash
# Refutation-balance (bs) diagnosis (2026-10-26): bs lost 4-124 to qprp2 even after the pick and precedence fixes;
# suspected widening starvation (leaf sd 0.15 logits makes a new proposal look hopeless, nodes keep ~2 children, max
# over 2 replies hides refutations). Variants, 64 pairs each at 800 visits vs qprp2, gen1365:
#   bsso    bs selection among children, progressive widening as qprp2 (tsso=1)
#   bs05    leaf sd 0.5 logits (the static -> searched spread, frontier_calib.py)
#   bs05so  both
cd /home/matir/playground
while pgrep -x xchain.sh > /dev/null; do sleep 30; done
WATCH=bs2.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/bs2; BIN=$O/minions-engine; G=$D/nets/gen1365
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
m bsso "bs=0.15+tsso=1" 4601
m bs05 "bs=0.5" 4602
m bs05so "bs=0.5+tsso=1" 4603
echo "$(date +%H:%M) bs2 done" >> $R
