#!/bin/bash
# After train1's matches: offline value quality (deep trees) of the train1 nets and gen1365.
cd /home/matir/playground
D=data/models/minions/lattice537; A=$D/deep/analysis
while ! grep -q "^done" $D/bigtree/train1/results.txt; do sleep 20; done
bash scripts/minions/lattice537/deep/analysis/states_nets.sh $D/nets/gen1365 $D/bigtree/train1/bt1_V $D/bigtree/train1/bt1_M $D/bigtree/train1/bt1_C
python/.venv/bin/python scripts/minions/lattice537/deep/analysis/vq.py $A/rs_gen1365.bin $A/rs_bt1_V.bin $A/rs_bt1_M.bin $A/rs_bt1_C.bin > $D/bigtree/train1/vq.txt 2>&1
