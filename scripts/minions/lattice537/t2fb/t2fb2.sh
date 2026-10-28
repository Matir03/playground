#!/bin/bash
# Tier-1 feedback ON (2026-10-27, user: tier 1 should feed the lattice by updating the turns' values). Until now a sink
# returned its static net value forever; t1x t2fb=1 writes each turn's searched tier-1 value to its sink after every
# backup through it, and later returns use it. vs qprp2, 128 balanced-opening games each:
#   t2fb      feedback on (mean-of-returns Q)
#   t2fbq2    feedback on + EWMA Q (alpha 0.25) over first-found turns
cd /home/matir/playground
while pgrep -x t2q.sh > /dev/null || pgrep -x t2fb.sh > /dev/null || pgrep -x ktest.sh > /dev/null; do sleep 30; done
WATCH=t2fb2.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2fb; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt; OPEN="--openings $D/openings_even256.bin --even-bid"
QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2"
match() {  # name a-spec b-spec seed
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$2" --b "$3" --pairs 64 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
match t2fb_vs_qprp2 "$QP+t2fb=1:vprior=100:$G" "$QP:vprior=100:$G" 5301
match t2fbq2_vs_qprp2 "$QP+t2fb=1+t2q=2:vprior=100:$G" "$QP:vprior=100:$G" 5302
echo "$(date +%H:%M) t2fb2 done" >> $R
