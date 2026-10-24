#!/bin/bash
B=data/models/minions/lattice537/deep/matchbench
cd /home/matir/playground
export BIN=./target-ts/release/minions-engine
bash $B/bench.sh par_cg1 16 8 LATTICE_CUDA_GRAPH=1
bash $B/bench.sh par_cg_s2_1 16 8 LATTICE_CUDA_GRAPH=1 LATTICE_SESSIONS=2
bash $B/bench.sh par_cg_s2_2 16 8 LATTICE_CUDA_GRAPH=1 LATTICE_SESSIONS=2
bash $B/bench.sh par_cg2 16 8 LATTICE_CUDA_GRAPH=1
bash $B/bench.sh par_base 16 8 X=0
echo done2 >> $B/results.txt
