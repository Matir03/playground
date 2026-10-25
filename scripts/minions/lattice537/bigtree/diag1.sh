#!/bin/bash
# Harvest-bias diagnosis (2026-10-24): 10-min tagged base-mode run (plain max, as g1), then gen1365's predictions
# on its harvested records (learner --dump-preds).
cd /home/matir/playground
D=data/models/minions/lattice537; O=$D/bigtree/diag1
BIN=./target-ts2/release/minions-engine EXTRA="--harvest-turn-min 1" scripts/minions/lattice537/bigtree/smoke.sh $O 600
P=$D/nets/gen1365
python/.venv/bin/python python/minions_lattice_learner.py --data $O --t2-sub t2h --t1 $P/net.pt --t1-arch pos:96x8 --init $P/t2.pt --arch 96x6 \
  --lview --t1-node --out $O.tmpnet --dump-preds $O.preds.npz > $O.dump.log 2>&1
echo "done $?" >> $O.dump.log
