#!/bin/bash
# Trunk-conditioned NNUE A/B (2026-10-31, user: the NNUE replaces the tier-2 net on top of the trunk; trunk projection
# into the accumulator, commits updated incrementally). Fresh rows with position/expansion ids and trunk images on
# game positions 6000..9000 (k 16), then four arms on the same rows and position split: control, +trunk, +rank
# (listwise sibling loss, the energy idea), +trunk+rank. Waits for tgrid.sh / n8game.sh (one GPU job at a time).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x tgrid.sh > /dev/null || pgrep -x tgrid2.sh > /dev/null || pgrep -x n8game.sh > /dev/null; do sleep 30; done
[ -f $O/trunk_rows.done ] || { $O/minions-engine.trunk rw-value --positions $O/game_pool.bin --net $D/nets/gen1356 --first 6000 --count 3000 --k 16 \
  --secs 30 --threads 16 --ep trt --guide-tau 0.03 --guide-c 1.0 --seed 61 --dump $O/rows_trunk.bin > /dev/null 2> $O/rows_trunk.err && touch $O/trunk_rows.done; }
n=$(( $(stat -c %s $O/rows_trunk.bin) / 262 * 262 )); truncate -s $n $O/rows_trunk.bin
echo "$(date +%H:%M) trunk rows: $((n / 262)) rows, $(grep -c 'turns in' $O/rows_trunk.err) positions" >> $R
for arm in "m3:--ids-only" "m3t:--trunk" "m3r:--ids-only --rank 0.5" "m3tr:--trunk --rank 0.5"; do
  name=${arm%%:*}; fl=${arm#*:}
  [ -f $O/$name/n8.bin ] && continue
  $PY scripts/minions/lattice537/nnue/n8train.py --rows $O/rows_trunk.bin --out $O/$name --l1 1024 --epochs 3 --batch 8192 --lr 2e-3 \
    --threads 8 --split-pos $fl > $O/$name.log 2>&1
  echo "$(date +%H:%M) $name ($fl): $(grep '^step' $O/$name.log | tail -1)" >> $R
done
echo "$(date +%H:%M) n8trunk done" >> $R
