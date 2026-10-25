#!/bin/bash
# Kid-floor check (2026-10-24): 10-min base-mode run with --kid-floor 32 (equal-budget kid targets in t2k/),
# then gen1365's predictions on t2k (learner --dump-preds) for coverage/agreement checks.
cd /home/matir/playground
D=data/models/minions/lattice537; O=$D/bigtree/floor1; P=$D/nets/gen1365
BIN=./target-ts2/release/minions-engine EXTRA="--kid-floor 32" scripts/minions/lattice537/bigtree/smoke.sh $O 600
source scripts/ort-env.sh > /dev/null 2>&1
python/.venv/bin/python python/minions_lattice_learner.py --data $O --t2-sub t2k --t1 $P/net.pt --t1-arch pos:96x8 --init $P/t2.pt --arch 96x6 \
  --lview --t1-node --out $O.tmpnet --dump-preds $O.preds.npz > $O.dump.log 2>&1
echo "done $?" >> $O.dump.log
