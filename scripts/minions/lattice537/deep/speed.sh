#!/bin/bash
# Speed test: 3 positions x 32k tier-1 visits (pw16, gen 1356), 3 trees in parallel, 1365 in flight each; GPU sampled every 5 s.
cd /home/matir/playground
D=data/models/minions/lattice537
O=$D/deep/speed
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
B=./target-dev/release/minions-engine
NET=$D/nets/gen1356
[ -e $D/STOP ] && ! ps -eo args | grep -q "^bash $D/cycle.sh" || { echo "cycle running" > $O/status; exit 1; }
( while :; do /mnt/c/Windows/System32/nvidia-smi.exe --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader | tr -d '\r' >> $O/gpu.log; sleep 5; done ) &
GP=$!
CPS=800,3200,8000,16000,32000
/usr/bin/time -v $B lattice-pick --spec pw=16/0.5:vprior=100:$NET --positions $D/deep/positions.bin --first 0 --count 3 --threads 3 --inflight 1365 --checkpoints $CPS --out $O/pick.jsonl --refs $O/refs.bin --save-trees $O/trees --save-lattice-depth 99 > $O/run.log 2>&1
echo "exit $? $(date +%T)" >> $O/status
kill $GP
grep -E "Maximum resident|Elapsed" $O/run.log >> $O/status
