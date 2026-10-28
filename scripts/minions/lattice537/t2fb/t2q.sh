#!/bin/bash
# Tier-2 PUCT Q (2026-10-27, user's design: Q should predict the next widening's value -- an EWMA of the turns found
# below a kid in discovery order -- not a mean of returns). Offline (next_widen.py): EWMA(0.25) predicts a node's next
# discovery best (corr 0.76 vs mean 0.74, max 0.64) but every history predictor ranks SIBLINGS at chance (0.49-0.52),
# while static kid values / priors reach ~0.6. vs qprp2 (mean Q), 128 balanced-opening games each:
#   t2q1    Q = the kid's net value only;  t2q2    EWMA alpha 0.25;  t2q2a5  EWMA alpha 0.5
cd /home/matir/playground
while pgrep -x t2fb.sh > /dev/null || pgrep -x ktest.sh > /dev/null; do sleep 30; done
WATCH=t2q.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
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
match t2q1_vs_qprp2 "$QP+t2q=1:vprior=100:$G" "$QP:vprior=100:$G" 5201
match t2q2_vs_qprp2 "$QP+t2q=2:vprior=100:$G" "$QP:vprior=100:$G" 5202
match t2q2a5_vs_qprp2 "$QP+t2q=2+t2qa=0.5:vprior=100:$G" "$QP:vprior=100:$G" 5203
echo "$(date +%H:%M) t2q done" >> $R
