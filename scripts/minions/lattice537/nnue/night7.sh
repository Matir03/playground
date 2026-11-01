#!/bin/bash
# Per-node slot head vs per-child NNUE on the same data (rows_slot + rows_slot2, 2026-11-01; holdout = positions
# id % 33 == 0 in both): s1 (slot head, l1 1024, hid 32), s2 (hid 64), control c_slot (n8train --energy 1.0
# --split-pos, per-child forwards). Compare energy KL / top-1, value corr / mae, sibling regret; the slot head also
# reports its sd calibration (+-1 / +-2 sd coverage).
cd /home/matir/playground
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x t1sweep.sh > /dev/null || pgrep -x night6.sh > /dev/null || pgrep -x night3.sh > /dev/null; do sleep 60; done
F="$O/rows_slot.bin $O/rows_slot2.bin"
for v in "s1|--hid 32" "s2|--hid 64"; do
  IFS='|' read -r name flags <<< "$v"
  [ -f $O/$name/slot.pt ] || $PY $S/nnue/slottrain.py --data $F --out $O/$name --epochs 3 --batch 2048 --lr 2e-3 --threads 8 $flags > $O/$name.log 2>&1
  echo "$(date +%H:%M) night7 slot head $name ($flags): $(grep '^step' $O/$name.log | tail -1 | cut -d'|' -f2-)" >> $R
done
[ -f $O/c_slot/n8.bin ] || $PY $S/nnue/n8train.py --rows $F --out $O/c_slot --l1 1024 --epochs 3 --batch 8192 --lr 2e-3 --threads 8 --split-pos \
  --energy 1.0 > $O/c_slot.log 2>&1
echo "$(date +%H:%M) night7 per-child control c_slot: $(grep '^step' $O/c_slot.log | tail -1 | cut -d'|' -f2-7)" >> $R
echo "$(date +%H:%M) night7 done" >> $R
