#!/bin/bash
# m6e vs m5e head to head (2026-10-31 17:00): the same cheap config (spawn walk, feedback, necro check), 1000 visits each,
# 32 pairs -- isolates the NNUE (vs production both score 0.26-0.31, too close for 64 games there).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt; C="1.0,lite=2,fpu=0,ws=1,fb=2"
python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=$C@$O/m6e/n8.bin:$G" --b "pw=16/0.5:cheap=$C@$O/m5e/n8.bin:$G" \
  --n1 1000 --n1-b 1000 --pairs 32 --threads 32 --seed 9001 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/h2h56.jsonl > $O/h2h56.log 2>&1
echo "$(date +%H:%M) h2h m6e (A) vs m5e (B), 1000 visits each: $(grep '^A score' $O/h2h56.log || tail -1 $O/h2h56.log)" >> $R
