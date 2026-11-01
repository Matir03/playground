#!/bin/bash
# The user's walk rule in play (2026-10-31 23:05): old tier 1 with wq=1 (max of live children, unvisited = parent seed, exhausted out) + lz=1, m5e, A 2000 vs gen1365 production 800 (fb2 at 2000: 0.312).
# production (A 2000 visits vs B 800), different seeds from eval3's m4e games.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"

A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m5e/n8.bin:$G"
if [ ! -f $O/g10_et.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 9601 \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g10_et.jsonl > $O/g10_et.log 2>&1 && touch $O/g10_et.done
fi
echo "$(date +%H:%M) games10 games m5e wq lz (seed rule walk) (A 2000 visits vs B 800): $(grep '^A score' $O/g10_et.log || tail -1 $O/g10_et.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/g10_et.jsonl | tr '\n' ' ')" >> $R
echo "$(date +%H:%M) games10 done" >> $R
