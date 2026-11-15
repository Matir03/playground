#!/bin/bash
# After deepcmp.sh: smooth_ab.sh again (2 epochs; the first try ran 0.5 because start_cycle.sh exports EPOCHS).
cd /home/matir/playground; P=data/models/minions/lattice537/policy
sleep 60
until grep -q "^done" $P/deepcmp/deepcmp.log 2>/dev/null; do sleep 30; done
bash scripts/minions/lattice537/policy/smooth_ab.sh > $P/smooth/smooth_ab.log 2>&1
