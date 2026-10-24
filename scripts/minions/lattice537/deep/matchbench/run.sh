#!/bin/bash
B=data/models/minions/lattice537/deep/matchbench
cd /home/matir/playground
bash $B/bench.sh base1 16 8 X=0
bash $B/bench.sh cg1 16 8 LATTICE_CUDA_GRAPH=1
bash $B/bench.sh cg2 16 8 LATTICE_CUDA_GRAPH=1
bash $B/bench.sh base2 16 8 X=0
echo done >> $B/results.txt
