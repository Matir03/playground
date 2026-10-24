#!/bin/bash
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537
/usr/bin/time -v ./target-dev/release/minions-engine deep-states --run $D/deep/run32k --out $D/deep/analysis/root_states.bin --threads 8 > $D/deep/analysis/states.log 2>&1
echo "exit $? $(date +%T)" >> $D/deep/analysis/states.log
