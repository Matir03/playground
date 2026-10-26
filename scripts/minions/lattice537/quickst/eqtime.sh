#!/bin/bash
# Equal time (2026-10-25): quickp (quick at fresh nodes only, plain PUCT at visited ones) was 2.3x faster per search
# (3.20 vs 7.43 s at 800 visits) and tied plain at equal visits (0.484). Here quickp at 1840 visits vs plain at 800
# (A's own budget via --n1-b for B), 64 pairs, gen1365; then rp2 replicated at equal visits (new seed).
cd /home/matir/playground
while pgrep -x qbench.sh > /dev/null; do sleep 30; done
WATCH=eqtime.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/quickst; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
m() {  # name specA specB seed n1 n1_b
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:$2vprior=100:$G --b pw=16/0.5:$3vprior=100:$G \
    --pairs 64 --n1 $5 --n1-b $6 --threads 32 --seed $4 --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  grep -q '^A score' $O/$1.log && touch $O/$1.done
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m qp1840_vs_plain800 "quickp:t1x=bp=inf:" "t1x=bp=inf:" 4311 1840 800
m rp2_vs_plain_rep "t1x=bp=inf,rp=0.5,rl=2:" "t1x=bp=inf:" 4312 800 800
echo "$(date +%H:%M) eqtime done" >> $R
