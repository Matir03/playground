#!/bin/bash
# Step 2 of the large-tree plan (2026-10-24): deep trees under MAX tier-1 backup for calibrating the training
# visit threshold / estimator: positions 0-59 of deep/positions.bin, 16k visits, pw16, gen 1365, 6 trees x 32 in
# flight; trees + all lattices saved. Runs after the t2vprior matches, with the cycle stopped.
cd /home/matir/playground
D=data/models/minions/lattice537
O=$D/deep/max16k
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
while ! grep -q "^done" $D/t2vprior/results.txt 2>/dev/null; do sleep 20; done
[ -e $D/STOP ] && ! ps -eo args | grep -q "^bash $D/cycle.sh" || { echo "cycle running" > $O/status; exit 1; }
echo "start $(date +%T)" >> $O/status
/usr/bin/time -v ./target/release/minions-engine lattice-pick --spec pw=16/0.5:t1x=bp=inf:vprior=100:$D/nets/gen1365 --positions $D/deep/positions.bin \
  --first 0 --count 60 --threads 6 --inflight 32 --checkpoints 800,2000,4000,8000,16000 --out $O/pick.jsonl --refs $O/refs.bin \
  --save-trees $O/trees --save-lattice-depth 99 > $O/run.log 2>&1
echo "exit $? $(date +%T)" >> $O/status
grep -E "Maximum resident|Elapsed" $O/run.log >> $O/status
