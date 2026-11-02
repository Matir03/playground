#!/bin/bash
# Production scaling, more seeds (2026-11-02): 1600 vs 800 = 0.573 (3 seeds), 3200 vs 800 = 0.570 on seed 9601 -> flat past
# 1600? Seeds 10031 and 10041 for both 1600 and 3200 (vs 800).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night42.sh > /dev/null; do sleep 30; done
for nv in 1600 3200; do
  for sd in 10031 10041; do
    tag=g46_p${nv}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$Q" --b "$Q" --n1 $nv --n1-b 800 --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night43 prod $nv vs prod 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
  done
done
echo "$(date +%H:%M) night43 done" >> $R
