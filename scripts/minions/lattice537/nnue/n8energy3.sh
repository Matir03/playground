#!/bin/bash
# More energy rows (2026-10-31 06:55; m5e on 3.4x m4e's data won 0.312 vs 0.234-0.250 in equal-time games): the
# prior-guided walk on 4000 unused game positions (game_pool2.bin), then m6e on all energy rows (~52M).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; R=$O/results.txt; PY=python/.venv/bin/python; S=scripts/minions/lattice537/nnue
[ -f $O/energy3_rows.done ] || { RW_GUIDE_PRIOR=1 $O/minions-engine.energy rw-value --positions $O/game_pool2.bin --net $D/nets/gen1356 --first 0 --count 4000 \
  --k 16 --secs 30 --threads 16 --ep trt --guide-tau 0.03 --guide-c 1.0 --seed 101 --dump $O/rows_energy3.bin > /dev/null 2> $O/rows_energy3.err && touch $O/energy3_rows.done; }
n=$(( $(stat -c %s $O/rows_energy3.bin) / 262 * 262 )); truncate -s $n $O/rows_energy3.bin
echo "$(date +%H:%M) energy3 rows: $((n / 262)) rows, $(grep -c 'turns in' $O/rows_energy3.err) positions" >> $R
while pgrep -x games5.sh > /dev/null; do sleep 30; done
[ -f $O/m6e/n8.bin ] || { $PY $S/n8train.py --rows $O/rows_energy.bin $O/rows_energy2.bin $O/rows_energy3.bin --out $O/m6e --l1 1024 --epochs 3 --batch 8192 \
  --lr 2e-3 --threads 8 --split-pos --energy 1.0 > $O/m6e.log 2>&1; $O/minions-engine.energy n8-check --net $O/m6e/n8.bin --cases $O/m6e/parity.jsonl >> $O/m6e.log 2>&1; }
echo "$(date +%H:%M) m6e: $(grep '^step' $O/m6e.log | tail -1 | cut -d'|' -f2-) | $(tail -1 $O/m6e.log)" >> $R
