#!/bin/bash
# Deep trees for a learned tier-1 head (2026-11-03: tier 2's lattice gives no usable turn prior / unvisited mass ->
# learn one from deep trees): positions 312-623 of deep/positions.bin, 32k tier-1 visits, PRODUCTION qprp2 search
# (quickp + rp2 + max backup, vprior 100), gen 1365; 6 trees x 256 in flight; trees + all lattices saved (zstd, ~18 GB).
cd /home/matir/playground
D=data/models/minions/lattice537
O=$D/deep/run32kq
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
B=$D/nnue8/minions-engine.memo
NET=$D/nets/gen1365
[ -e $D/STOP ] && ! ps -eo args | grep -q "^bash $D/cycle.sh" || { echo "cycle running" > $O/status; exit 1; }
echo "start $(date +%T)" >> $O/status
/usr/bin/time -v $B lattice-pick --spec "pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$NET" --positions $D/deep/positions.bin --first 312 --count 312 \
  --threads 6 --inflight 256 --checkpoints 800,3200,8000,16000,32000 --out $O/pick.jsonl --refs $O/refs.bin --save-trees $O/trees --save-lattice-depth 99 > $O/run.log 2>&1
echo "exit $? $(date +%T)" >> $O/status
grep -E "Maximum resident|Elapsed" $O/run.log >> $O/status
echo "$(date +%H:%M) run32kq done: $(tail -3 $O/status | tr '\n' ' ')" >> $D/nnue8/results.txt
