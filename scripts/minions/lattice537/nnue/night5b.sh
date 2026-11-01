#!/bin/bash
# Energy-weight sweep continued (2026-11-01): night5's turn-compare A-B on the same 120 lost positions rose with the
# energy (listwise prior) weight: 0.5 -0.024, 1.0 (m6e) -0.021, 2.0 +0.001. v_e4 and v_e8, same recipe and scoring.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
E="$O/rows_energy.bin $O/rows_energy2.bin $O/rows_energy3.bin"
while pgrep -x night5.sh > /dev/null || pgrep -x satcap.sh > /dev/null; do sleep 60; done
for v in "v_e4|--l1 1024 --epochs 3 --energy 4.0" "v_e8|--l1 1024 --epochs 3 --energy 8.0"; do
  IFS='|' read -r name flags <<< "$v"
  [ -f $O/$name/n8.bin ] || $PY $S/nnue/n8train.py --rows $E --out $O/$name --batch 8192 --lr 2e-3 --threads 8 --split-pos $flags > $O/$name.log 2>&1
  echo "$(date +%H:%M) night5 train $name: $(grep '^step' $O/$name.log | tail -1 | cut -d'|' -f2-6)" >> $R
  out=$O/tc_n5_$name.jsonl
  [ -f $O/$name/n8.bin ] && { [ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/$name/n8.bin:$G" \
    --b "$Q" --reference "$Q" --n1-a 800 --n1-b 800 --n1-ref 3200 --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out; }
  echo "$(date +%H:%M) night5 tc $name: $(python3 $S/nnue/tc.py $out 2>&1 | cut -c1-160)" >> $R
done
echo "$(date +%H:%M) night5b done" >> $R
