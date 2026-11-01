#!/bin/bash
# Visit scaling for m5e after the walk-memory fix (2026-10-31 17:30; nodes no longer keep accumulators, -56% walk
# memory; games5's n3000 was OOM-killed): A 3000 then 4000 visits vs gen1365 production 800, 32 pairs each.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for v in "n3000|3000|9101" "n4000|4000|9201"; do
  IFS='|' read -r name n1 seed <<< "$v"
  [ -f $O/g7_$name.done ] && continue
  python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,fb=2@$O/m5e/n8.bin:$G" --b "$Q" --n1 $n1 --n1-b 800 \
    --pairs 32 --threads 32 --seed $seed --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g7_$name.jsonl \
    > $O/g7_$name.log 2>&1 && touch $O/g7_$name.done
  echo "$(date +%H:%M) games7 m5e $name (A $n1 visits vs B 800): $(grep '^A score' $O/g7_$name.log || tail -1 $O/g7_$name.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/g7_$name.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) games7 done" >> $R
