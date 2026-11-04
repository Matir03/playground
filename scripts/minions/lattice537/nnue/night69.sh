#!/bin/bash
# Sanity (2026-11-03): lattice sessions only change batching, not the search -> production qprp2 with
# LATTICE_SESSIONS=3 vs the same at 1 (match default) should be ~0.5. Match engines read LATTICE_SESSIONS per process,
# so this runs two separate matches vs a fixed reference instead: both arms vs qprp2 at 800, seeds 9601/10011.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.memo
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for ses in 3 1; do
  for sd in 9601 10011; do
    tag=g72_ses${ses}_$sd
    [ -f $O/$tag.done ] || { LATTICE_SESSIONS=$ses python3 $S/chunked_match.py $BIN steps-match --a "$Q" --b "$Q" --n1 800 --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night69 qprp2 self-match with LATTICE_SESSIONS=$ses seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
  done
done
echo "$(date +%H:%M) night69 done" >> $R
