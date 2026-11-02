#!/bin/bash
# Value of throughput for PRODUCTION (2026-11-02): the pipeline restructure's payoff is more tier-1/tier-2 work per
# second; how much is 2x worth? prod 1600 vs prod 800 on the 3 table seeds (the cheap player gained ~0 from 2x visits).
# Hybrid ceiling note: oracle max(cheap, prod) turn on the 120 lost positions is only +0.024 +- 0.007 over prod.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night20.sh > /dev/null; do sleep 30; done
for sd in 9601 10011 10021; do
  tag=g24_p1600_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$Q" --b "$Q" --n1 1600 --n1-b 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night21 prod 1600 vs prod 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) night21 done" >> $R
