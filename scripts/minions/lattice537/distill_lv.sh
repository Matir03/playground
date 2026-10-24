#!/bin/bash
# Athenan-537 distillation data in the lattice view (lview.rs, 2026-10-06).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537
cp $D/openings.bin $D/distill_lv.pool
./target/release/minions-engine lattice-gen --out $D/distill_lv --onnx data/models/minions/steps/nets/gen537/value_sparse.onnx \
  --secs ${SECS:-2700} --start-turn-mean 10 --seed 61006 --workers 16 --games 4 --inflight 64 \
  --distill-tau 0.02 --distill-frac 0.03 --lview --pool $D/distill_lv.pool > $D/distill_lv.log 2>&1
echo "exit $?" >> $D/distill_lv.log
touch $D/distill_lv/DONE
