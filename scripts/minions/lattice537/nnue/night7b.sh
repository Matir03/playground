#!/bin/bash
# Slot head + option feature delta (2026-11-01; s3 slot-only lost in games 0.125 vs per-child 0.328, within-node corr
# with per-child outputs only 0.38-0.77): s4 (--delta, hid 32) and s5 (--delta, hid 64), both on m5e's frozen
# transformer, full rows_slot + rows_slot2; compare holdout with s3 (corr 0.895, KL 0.158, top-1 0.632) and the
# per-child control c_slot (0.906, 0.128, 0.666).
cd /home/matir/playground
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x gpucap.sh > /dev/null || pgrep -x night7.sh > /dev/null; do sleep 60; done
F="$O/rows_slot.bin $O/rows_slot2.bin"
for v in "s4|--hid 32" "s5|--hid 64"; do
  IFS='|' read -r name flags <<< "$v"
  [ -f $O/$name/slot.pt ] || $PY $S/nnue/slottrain.py --data $F --out $O/$name --epochs 3 --batch 2048 --lr 2e-3 --threads 8 --ft-from $O/m5e/n8.pt \
    --delta $flags > $O/$name.log 2>&1
  echo "$(date +%H:%M) night7b slot head + delta $name ($flags): $(grep '^step' $O/$name.log | tail -1 | cut -d'|' -f2-)" >> $R
done
echo "$(date +%H:%M) night7b done" >> $R
