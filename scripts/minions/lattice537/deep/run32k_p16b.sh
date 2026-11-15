#!/bin/bash
# Training set for deep-tree distillation (2026-11-15): positions 312-1247 (run32k_p16 positions 0-311 stay the held-out set).
# Deep trees with production search (user 2026-11-14: the old run32k used mean backup; p=16 was the only backup
# that kept improving with depth: 0.531 @1600 -> 0.604 @3200 -> 0.672 @6400 vs max). Same 312 positions as run32k,
# gen 1356, pw16/0.5 + quickp + tier-2 reuse + take, tier-1 power-mean p=16, 16 in flight per tree (production),
# 5 trees at a time (RSS), 32k visits with pick checkpoints; trees only (lattices are 17 GB and unused).
# Waits for the GPU (policy/frw_match.sh).
cd /home/matir/playground
D=data/models/minions/lattice537; O=$D/deep/run32k_p16b; mkdir -p $O
source scripts/ort-env.sh > /dev/null 2>&1
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)   # production engine env
export LATTICE_CUDA_GRAPH=1
B=$O/bin/minions-engine; NET=$D/nets/gen1356
SPEC="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1:vprior=100:$NET"
sleep 1
cat > $O/deep.json <<J
{"positions": "../positions.bin", "net": "$NET", "spec": "$SPEC", "seed": 1, "inflight": 16, "threads": 5,
 "checkpoints": [800, 1600, 3200, 8000, 16000, 32000]}
J
echo "start $(date +%T)" >> $O/status
( while :; do /mnt/c/Windows/System32/nvidia-smi.exe --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader | tr -d '\r' >> $O/gpu.log; sleep 10; done ) &
GP=$!
bash $D/deep/memguard.sh $O &
/usr/bin/time -v $B lattice-pick --spec "$SPEC" --positions $D/deep/positions.bin --first 312 --count 936 --threads 5 --inflight 16 \
  --checkpoints 800,1600,3200,8000,16000,32000 --out $O/pick.jsonl --refs $O/refs.bin --save-trees $O/trees > $O/run.log 2>&1
echo "exit $? $(date +%T)" >> $O/status
kill $GP
grep -E "Maximum resident|Elapsed" $O/run.log >> $O/status
