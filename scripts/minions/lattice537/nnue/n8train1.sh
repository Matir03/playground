#!/bin/bash
# First real nnue8 (2026-10-30): L1 1024 on the CPU rows + a snapshot of the GPU rows, trained on the GPU.
cd /home/matir/playground
D=data/models/minions/lattice537/nnue8
python/.venv/bin/python scripts/minions/lattice537/nnue/n8train.py --rows $D/rows_cpu_deep.bin $D/rows_cpu_open.bin $D/snap1_open.bin \
  --out $D/m1 --l1 1024 --epochs 4 --batch 8192 --lr 2e-3 --threads 8 > $D/m1.log 2>&1
$D/../nnue8/minions-engine n8-check --net $D/m1/n8.bin --cases $D/m1/parity.jsonl >> $D/m1.log 2>&1
