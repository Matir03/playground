#!/bin/bash
# bsn errs by neglect (2026-10-26 x-vs-y at 4k: where bsn's pick was worse, it had never found (5/20) or barely visited
# (median 6 visits) the better turn; where qprp2's was worse, qprp2 had visited bsn's pick a median 38 times). A child's
# first value scatters ~0.5 logits (~0.12) from its searched value (frontier_calib), but bsn's one-visit sd is
# sqrt(0.0044 + 0.0009) = 0.073. Wider one-visit sd, 64 pairs at 800 vs qprp2:
#   bsnw12  tsa=0.0135 (sd 0.12 at n = 1)      bsnw20  tsa=0.0391 (sd 0.20 at n = 1)
cd /home/matir/playground
while pgrep -x bsso_xy.sh > /dev/null || pgrep -x xhyb.sh > /dev/null; do sleep 30; done
WATCH=bsnw.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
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
m bsnw12 "bsn=1+tsso=1+bspk=100000+tsa=0.0135" 4711
m bsnw20 "bsn=1+tsso=1+bspk=100000+tsa=0.0391" 4712
echo "$(date +%H:%M) bsnw done" >> $R
