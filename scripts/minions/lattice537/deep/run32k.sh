#!/bin/bash
# Deep trees: positions 0-311 of deep/positions.bin, 32k tier-1 visits, pw16, gen 1356; 6 trees x 256 in flight (resumed; saved positions skipped); trees + all lattices saved (zstd).
cd /home/matir/playground
D=data/models/minions/lattice537
O=$D/deep/run32k
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
B=./target-dev/release/minions-engine
NET=$D/nets/gen1356
[ -e $D/STOP ] && ! ps -eo args | grep -q "^bash $D/cycle.sh" || { echo "cycle running" > $O/status; exit 1; }
echo "start $(date +%T)" >> $O/status
( while :; do /mnt/c/Windows/System32/nvidia-smi.exe --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader | tr -d '\r' >> $O/gpu.log; sleep 10; done ) &
GP=$!
/usr/bin/time -v $B lattice-pick --spec pw=16/0.5:vprior=100:$NET --positions $D/deep/positions.bin --first 0 --count 312 --threads 6 --inflight 256 --checkpoints 800,3200,8000,16000,32000 --out $O/pick.jsonl --refs $O/refs.bin --save-trees $O/trees --save-lattice-depth 99 > $O/run.log 2>&1
echo "exit $? $(date +%T)" >> $O/status
kill $GP
grep -E "Maximum resident|Elapsed" $O/run.log >> $O/status
