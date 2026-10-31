#!/bin/bash
# Energy NNUE (2026-10-31; the tier-2 prior ceiling showed the walk needs the prior, not better values): fresh rows from
# the prior-guided walk (RW_GUIDE_PRIOR) on game positions 9000..12000 with ids, trunk images and the teacher's prior
# logit per row; then arms m4e (value + energy), m4te (+ trunk), and the earlier trunk A/B on rows_trunk (m3, m3t);
# then n8night2.sh. Waits for the running trunk-row generator first (one GPU job at a time).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; R=$O/results.txt; PY=python/.venv/bin/python; S=scripts/minions/lattice537/nnue
while [ -n "$($S/find_gen.sh rows_trunk.bin)" ]; do sleep 30; done
n=$(( $(stat -c %s $O/rows_trunk.bin) / 262 * 262 )); truncate -s $n $O/rows_trunk.bin
echo "$(date +%H:%M) trunk rows: $((n / 262)) rows, $(grep -c 'turns in' $O/rows_trunk.err) positions" >> $R
[ -f $O/energy_rows.done ] || { RW_GUIDE_PRIOR=1 $O/minions-engine.energy rw-value --positions $O/game_pool.bin --net $D/nets/gen1356 --first 9000 --count 3000 \
  --k 16 --secs 30 --threads 16 --ep trt --guide-tau 0.03 --guide-c 1.0 --seed 81 --dump $O/rows_energy.bin > /dev/null 2> $O/rows_energy.err && touch $O/energy_rows.done; }
n=$(( $(stat -c %s $O/rows_energy.bin) / 262 * 262 )); truncate -s $n $O/rows_energy.bin
echo "$(date +%H:%M) energy rows: $((n / 262)) rows ($(( $(stat -c %s $O/rows_energy.bin.prior) / 4 )) priors), $(grep -c 'turns in' $O/rows_energy.err) positions" >> $R
tr() {  # tr <name> <rows> <flags>
  [ -f $O/$1/n8.bin ] && return
  $PY $S/n8train.py --rows $2 --out $O/$1 --l1 1024 --epochs 3 --batch 8192 --lr 2e-3 --threads 8 --split-pos $3 > $O/$1.log 2>&1
  $O/minions-engine.energy n8-check --net $O/$1/n8.bin --cases $O/$1/parity.jsonl >> $O/$1.log 2>&1
  echo "$(date +%H:%M) $1 ($3): $(grep '^step' $O/$1.log | tail -1 | cut -d'|' -f2-) | $(tail -1 $O/$1.log)" >> $R
}
tr m4e $O/rows_energy.bin "--energy 1.0"
tr m4te $O/rows_energy.bin "--energy 1.0 --trunk"
tr m3 $O/rows_trunk.bin "--ids-only"
tr m3t $O/rows_trunk.bin "--trunk"
echo "$(date +%H:%M) n8energy done" >> $R
