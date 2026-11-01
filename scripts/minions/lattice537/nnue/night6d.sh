#!/bin/bash
# m6tj1 (joint trunk lr x0.1; best fit: corr 0.950, mae 0.0500; tc -0.012) in games: 32 pairs vs production 800 at 2000
# visits, its own trunk images (jx_m6tj1). After night6c.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night6c.sh > /dev/null; do sleep 60; done
[ -f $O/g16_m6tj1.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m6tj1/n8.bin:$O/jx_m6tj1" \
  --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 9981 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/g16_m6tj1.jsonl > $O/g16_m6tj1.log 2>&1 && touch $O/g16_m6tj1.done; }
echo "$(date +%H:%M) night6d games m6tj1 (seed-rule walk, A 2000 vs B 800; m5e 0.328): $(grep '^A score' $O/g16_m6tj1.log || tail -1 $O/g16_m6tj1.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/g16_m6tj1.jsonl | tr '\n' ' ')" >> $R
echo "$(date +%H:%M) night6d done" >> $R
