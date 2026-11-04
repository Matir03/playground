#!/bin/bash
# Tier-2 net cost curve (rows x kids/row), GPU-exclusive: after tput30.
cd /home/matir/playground
while pgrep -x tput30.sh > /dev/null; do sleep 15; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; R=$O/results.txt
LATTICE_DIR=$D/nets/gen1365 timeout 900 $O/t2curve.test lattice_ort::tests::t2_cost_curve --ignored --nocapture > $O/t2curve.log 2>&1
echo "$(date +%H:%M) t2curve: $(grep 'tier2 rows' $O/t2curve.log | sed 's/  */ /g' | tr '\n' ';')" >> $R
echo "$(date +%H:%M) t2curve done" >> $R
