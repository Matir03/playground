#!/bin/bash
# Production wide waves at equal time (2026-11-02): in-flight 4 vs 16 at 800 visits scored +0.09 but at 2.5x time (~ what
# 2x visits buys). Wide waves for batching: in-flight 64 at 1200 / 1600 visits vs in-flight 16 at 800, 3 seeds, s/turn.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night44.sh > /dev/null; do sleep 30; done
for nv in 1200 1600; do
  for sd in 9601 10011 10021; do
    tag=g48_if64_${nv}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$Q" --b "$Q" --n1 $nv --n1-b 800 --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 64 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night45 prod in-flight 64 at $nv vs in-flight 16 at 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
  done
done
echo "$(date +%H:%M) night45 done" >> $R
