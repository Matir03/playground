#!/bin/bash
# Tier-2 repeat inhibition (user 2026-10-30): a turn already returned backs up 0, so widenings move to the next-best
# turn. qprp2 + inh=1 vs qprp2, gen1365 both sides, 128 games (64 pairs, even openings). Then the same at half the
# tier-1 visits (n1 400), where wasted widenings should cost more.
cd /home/matir/playground
WATCH=vinh.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/inh; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
OPEN="--openings $D/openings_even256.bin --even-bid"
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+inh=1:vprior=100:$G"; B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
m() {  # m <name> <n1> <seed>
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --pairs 64 --n1 $2 --threads 32 --seed $3 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m inh_vs_plain_800 800 7101
m inh_vs_plain_400 400 7102
echo "$(date +%H:%M) vinh done" >> $R
