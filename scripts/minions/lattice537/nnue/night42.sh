#!/bin/bash
# Value of throughput, production, further out (2026-11-02): prod 1600 vs 800 = 0.573 (3 seeds). Prod 3200 vs 800 on the
# 3 table seeds -> the scaling curve that sizes the payoff of the pipeline restructure (more tier-1+tier-2 per second).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night41.sh > /dev/null; do sleep 30; done
for sd in 9601 10011 10021; do
  tag=g45_p3200_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$Q" --b "$Q" --n1 3200 --n1-b 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night42 prod 3200 vs prod 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night42 done" >> $R
