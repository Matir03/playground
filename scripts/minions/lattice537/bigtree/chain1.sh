#!/bin/bash
# After the t2vprior matches: the smoke test, then the max-backup deep trees.
cd /home/matir/playground
D=data/models/minions/lattice537
while ! grep -q "^done" $D/t2vprior/results.txt 2>/dev/null; do sleep 20; done
scripts/minions/lattice537/bigtree/smoke.sh $D/bigtree/smoke 300
touch $D/bigtree/smoke.done
scripts/minions/lattice537/deep/max16k.sh
