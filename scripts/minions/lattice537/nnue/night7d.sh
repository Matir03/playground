#!/bin/bash
# Control (2026-11-01): slot heads (trained on rows_slot*) lost in the walk (0.125-0.141) though the delta head's
# holdout fit matched the per-child control c_slot -- is it the DATA? c_slot (per-child NNUE trained on the same
# rows_slot*) in the same walk, 32 pairs vs production 800 at 2000 visits (m5e, trained on rows_energy*: 0.328).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x eqwide.sh > /dev/null; do sleep 60; done
[ -f $O/g18_cslot.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/c_slot/n8.bin:$G" \
  --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 10021 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/g18_cslot.jsonl > $O/g18_cslot.log 2>&1 && touch $O/g18_cslot.done; }
echo "$(date +%H:%M) night7d games per-child c_slot (trained on rows_slot*; A 2000 vs B 800; m5e 0.328, slot heads 0.125-0.141): $(grep '^A score' $O/g18_cslot.log || tail -1 $O/g18_cslot.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/g18_cslot.jsonl | tr '\n' ' ')" >> $R
echo "$(date +%H:%M) night7d done" >> $R
