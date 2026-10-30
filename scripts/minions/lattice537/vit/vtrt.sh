#!/bin/bash
# T / Tc / R TensorRT latency (trt_bench.py), then the norm study resumes (vnorm.sh; F from its checkpoint).
cd /home/matir/playground
WATCH=vtrt.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537/vit; R=$D/results.txt
mkdir -p $D/trt_bench_cache
echo "$(date +%H:%M) --- TensorRT latency (trt_bench.py)" >> $R
timeout 3600 nice -n 19 python/.venv/bin/python scripts/minions/lattice537/vit/trt_bench.py $D/trt_bench_cache $D/R $D/T $D/Tc >> $R 2> $D/trt_bench.err
echo "$(date +%H:%M) vtrt done (exit $?)" >> $R
setsid nohup scripts/minions/lattice537/norm/vnorm.sh < /dev/null > /dev/null 2>&1 &
