#!/bin/bash
# More energy rows (2026-10-31 05:00): the prior-guided walk on game positions 12000..18000 (rows + .prior + .trunk), then
# m5e = value + energy on all energy rows (rows_energy + rows_energy2), position split.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; R=$O/results.txt; PY=python/.venv/bin/python; S=scripts/minions/lattice537/nnue
[ -f $O/energy2_rows.done ] || { RW_GUIDE_PRIOR=1 $O/minions-engine.energy rw-value --positions $O/game_pool.bin --net $D/nets/gen1356 --first 12000 --count 6000 \
  --k 16 --secs 30 --threads 16 --ep trt --guide-tau 0.03 --guide-c 1.0 --seed 91 --dump $O/rows_energy2.bin > /dev/null 2> $O/rows_energy2.err && touch $O/energy2_rows.done; }
n=$(( $(stat -c %s $O/rows_energy2.bin) / 262 * 262 )); truncate -s $n $O/rows_energy2.bin
echo "$(date +%H:%M) energy2 rows: $((n / 262)) rows, $(grep -c 'turns in' $O/rows_energy2.err) positions" >> $R
[ -f $O/m5e/n8.bin ] || { $PY $S/n8train.py --rows $O/rows_energy.bin $O/rows_energy2.bin --out $O/m5e --l1 1024 --epochs 3 --batch 8192 --lr 2e-3 \
  --threads 8 --split-pos --energy 1.0 > $O/m5e.log 2>&1; $O/minions-engine.energy n8-check --net $O/m5e/n8.bin --cases $O/m5e/parity.jsonl >> $O/m5e.log 2>&1; }
echo "$(date +%H:%M) m5e: $(grep '^step' $O/m5e.log | tail -1 | cut -d'|' -f2-) | $(tail -1 $O/m5e.log)" >> $R
