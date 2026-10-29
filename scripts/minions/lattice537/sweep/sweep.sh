#!/bin/bash
# Turn-value distributions (2026-10-28, user): 40 root positions (deep/positions.bin, every 93rd: spread over games and
# stages), each searched 200 visits (qprp2, gen1365); every turn found then gets its own fresh 200-visit search, read at
# 1,2,3,4,6,8,12,16,24,32,48,64,96,128,160,200 visits. Question: is the per-root distribution of the turns' 200-visit
# values (by discovery index k, and its top end) captured by a couple of scalars that far fewer visits can fit?
# Output sweep.jsonl (one line per turn, root mover's side); analysis: sweep_dist.py.
cd /home/matir/playground
while pgrep -x vfull.sh > /dev/null; do sleep 30; done
WATCH=sweep.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/sweep; G=$D/nets/gen1365
QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100"
$O/minions-engine lattice-sweep --spec "$QP:$G" --positions $D/deep/positions.bin --first 0 --count 40 --stride 93 --n-root 200 \
  --threads 32 --out $O/sweep.jsonl > $O/sweep.log 2>&1
echo "$(date +%H:%M) sweep exit $?: $(wc -l < $O/sweep.jsonl) turns; $(tail -1 $O/sweep.log)" >> $O/results.txt
