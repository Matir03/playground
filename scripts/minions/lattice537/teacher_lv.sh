#!/bin/bash
# Athenan-537 distillation data in the lattice view (lview.rs, 2026-10-06).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537
cp $D/openings.bin $D/teacher_lv.pool
./target/release/minions-engine lattice-gen --out $D/teacher_lv --onnx data/models/minions/steps/nets/gen537/value_sparse.onnx \
  --secs ${SECS:-1800} --start-turn-mean 10 --seed 61007 --workers 16 --games 4 --inflight 64 \
  --distill-tau 0.02 --distill-frac 0.03 --lview --teacher-view --pool $D/teacher_lv.pool > $D/teacher_lv.log 2>&1
echo "exit $?" >> $D/teacher_lv.log
touch $D/teacher_lv/DONE
