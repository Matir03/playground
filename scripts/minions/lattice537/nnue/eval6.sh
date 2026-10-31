#!/bin/bash
# m6e (energy rows from 13k positions, ~52M) in equal-time games vs gen1365 production 800 (2026-10-31 16:40).
# production (A 2000 visits vs B 800), different seeds from eval3's m4e games.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x eval3.sh > /dev/null; do sleep 30; done
A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,fb=2@$O/m6e/n8.bin:$G"
if [ ! -f $O/g6_et.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 8801 \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g6_et.jsonl > $O/g6_et.log 2>&1 && touch $O/g6_et.done
fi
echo "$(date +%H:%M) eval6 games m6e (A 2000 visits vs B 800): $(grep '^A score' $O/g6_et.log || tail -1 $O/g6_et.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/g6_et.jsonl | tr '\n' ' ')" >> $R
echo "$(date +%H:%M) eval6 done" >> $R
