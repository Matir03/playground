#!/bin/bash
# More spread in tier 2 (2026-10-30: the set-level replay favoured round robin over a PUCT stand-in): tier-2 PUCT
# constant c2 3 and 6 vs production 1.5 (qprp2, gen1365 both sides, 128 games each).
cd /home/matir/playground
WATCH=vc2.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/c2; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
OPEN="--openings $D/openings_even256.bin --even-bid"
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2"
m() {  # m <name> <c2> <seed>
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$Q+c2=$2:vprior=100:$G" --b "$Q:vprior=100:$G" --pairs 64 --n1 800 --threads 32 --seed $3 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m c2_3_vs_1.5 3 7201
m c2_6_vs_1.5 6 7202
echo "$(date +%H:%M) vc2 done" >> $R
