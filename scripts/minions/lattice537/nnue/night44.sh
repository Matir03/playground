#!/bin/bash
# Production per-search parallelism vs strength (2026-11-02): the batching design needs to know what in-flight costs in
# production (cheap: wide waves cost ~0.1 vs its colliding deterministic mode; 2026-10-24 note: prod in-flight 64 vs 16
# scored 0.219). A = prod 800 at in-flight 4 / 64 (--lattice-inflight), B = prod 800 at 16 (--lattice-inflight-b), 3 seeds.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night43.sh > /dev/null; do sleep 30; done
for inf in 4 64; do
  for sd in 9601 10011 10021; do
    tag=g47_if${inf}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$Q" --b "$Q" --n1 800 --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night44 prod in-flight $inf vs prod in-flight 16 (800 each) seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
  done
done
echo "$(date +%H:%M) night44 done" >> $R
