#!/bin/bash
# Search shape in games for m5e (2026-10-31 06:55; games are the gate): pw 8 (narrower root, more depth), pw 32, and
# 3000 visits at pw 16, each 32 pairs vs gen1365 production 800. Pauses the data generator meanwhile.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
trap '$S/nnue/gen_pause.sh cont' EXIT
for v in "pw8|8/0.5|2000|8501" "pw32|32/0.5|2000|8601" "n3000|16/0.5|3000|8701"; do
  IFS='|' read -r name pw n1 seed <<< "$v"
  [ -f $O/g5_$name.done ] && continue
  $S/nnue/gen_pause.sh stop > /dev/null
  python3 $S/chunked_match.py $BIN steps-match --a "pw=$pw:cheap=1.0,lite=2,fpu=0,ws=1,fb=2@$O/m5e/n8.bin:$G" --b "$Q" --n1 $n1 --n1-b 800 \
    --pairs 32 --threads 32 --seed $seed --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g5_$name.jsonl \
    > $O/g5_$name.log 2>&1 && touch $O/g5_$name.done
  echo "$(date +%H:%M) games5 m5e $name (pw=$pw, A $n1 visits vs B 800): $(grep '^A score' $O/g5_$name.log || tail -1 $O/g5_$name.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/g5_$name.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) games5 done" >> $R
