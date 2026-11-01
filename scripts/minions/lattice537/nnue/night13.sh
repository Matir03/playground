#!/bin/bash
# More energy rows (2026-11-01 afternoon): data is the lever that keeps showing up (m6e on 3 files +0.078 +- 0.060
# paired vs m5e on 2; energy weight peaked at 2). The prior-guided walk on game_pool2 positions 9500+ (unused), same
# settings as rows_energy3. Training on 4 files needs n8train to stop holding all rows in RAM (v_slot hit 27 GB).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; R=$O/results.txt
while pgrep -x night12.sh > /dev/null; do sleep 60; done
[ -f $O/energy4_rows.done ] || { RW_GUIDE_PRIOR=1 $O/minions-engine.energy rw-value --positions $O/game_pool2.bin --net $D/nets/gen1356 --first 9500 --count 5000 \
  --k 16 --secs 30 --threads 16 --ep trt --guide-tau 0.03 --guide-c 1.0 --seed 131 --dump $O/rows_energy4.bin > /dev/null 2> $O/rows_energy4.err && touch $O/energy4_rows.done; }
n=$(( $(stat -c %s $O/rows_energy4.bin) / 262 * 262 )); truncate -s $n $O/rows_energy4.bin
echo "$(date +%H:%M) night13 energy4 rows: $((n / 262)) rows, $(grep -c 'turns in' $O/rows_energy4.err) positions" >> $R
echo "$(date +%H:%M) night13 done" >> $R
