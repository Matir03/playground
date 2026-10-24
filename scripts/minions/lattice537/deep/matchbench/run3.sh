#!/bin/bash
B=data/models/minions/lattice537/deep/matchbench
cd /home/matir/playground
export BIN=./target-ts/release/minions-engine
EXTRA="--lattice-inflight 32" bash $B/bench.sh par_cg_if32_1 16 8 LATTICE_CUDA_GRAPH=1
EXTRA="--lattice-inflight 64" bash $B/bench.sh par_cg_if64_1 16 8 LATTICE_CUDA_GRAPH=1
EXTRA="--lattice-inflight 32" bash $B/bench.sh par_cg_if32_2 16 8 LATTICE_CUDA_GRAPH=1
echo done3 >> $B/results.txt
