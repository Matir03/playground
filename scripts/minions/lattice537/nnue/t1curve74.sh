#!/bin/bash
# t1curve74 (after if73): tier-1 cost by rows (trunk + value) beside the tier-2 curve, GPU-exclusive.
cd /home/matir/playground
while pgrep -x if73.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; R=$O/results.txt
LATTICE_DIR=$D/nets/gen1365 timeout 1500 $O/t2curve.test lattice_ort::tests::t2_cost_curve --ignored --nocapture > $O/t1curve74.log 2>&1
echo "$(date +%H:%M) t1curve74: $(grep 'tier1 rows' $O/t1curve74.log | sed 's/  */ /g' | tr '\n' ';')" >> $R
echo "$(date +%H:%M) t1curve74 done" >> $R
