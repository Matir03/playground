#!/bin/bash
# quickp + rp2 together at equal time (2026-10-25): quickp alone 0.562 at equal time (1840 vs 800), rp2 alone 0.547
# pooled at equal visits (256 games). quickp+rp2 at 1840 visits vs plain at 800, 64 pairs, gen1365.
cd /home/matir/playground
while pgrep -x round2.sh > /dev/null || pgrep -x eqtime.sh > /dev/null || pgrep -x refute.sh > /dev/null; do sleep 30; done
WATCH=combo.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/quickst; BIN=$O/minions-engine2; G=$D/nets/gen1365; R=$O/results.txt
if [ ! -f $O/qprp2_vs_plain.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:quickp:t1x=bp=inf,rp=0.5,rl=2:vprior=100:$G --b pw=16/0.5:t1x=bp=inf:vprior=100:$G \
    --pairs 64 --n1 1840 --n1-b 800 --threads 32 --seed 4321 --opening-turns 2 --even-bid --game-log $O/qprp2_vs_plain.jsonl > $O/qprp2_vs_plain.log 2>&1
  grep -q '^A score' $O/qprp2_vs_plain.log && touch $O/qprp2_vs_plain.done
  echo "$(date +%H:%M) qprp2_1840_vs_plain800: $(grep '^A score' $O/qprp2_vs_plain.log || tail -2 $O/qprp2_vs_plain.log)" >> $R
fi
echo "$(date +%H:%M) combo done" >> $R
