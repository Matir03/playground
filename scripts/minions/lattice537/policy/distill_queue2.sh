#!/bin/bash
# Replaces distill_queue.sh's tail (2026-11-17): after the running visits distill, the 32k repeatability test
# (repeat_deep.sh), then the visits1 distill.
cd /home/matir/playground
D=data/models/minions/lattice537; P=$D/policy; O=$P/pdistill
while ps -eo args | grep -q "^python/.venv/bin/python python/minions_policy_distill.py"; do sleep 60; done
echo "=== repeat_deep ($(date +%T))"; bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep.log 2>&1; tail -12 $P/repeat_deep.log
TRAIN="$P/deepnight/run/deep $P/deept2/train/deep"; HOLD="$P/deept2/hold/deep"
if [ ! -f $O/visits1/run.json ]; then
  echo "=== visits1 ($(date +%T))"
  MINIONS_N=7 python/.venv/bin/python python/minions_policy_distill.py --base $D/nets/gen1356 --train $TRAIN --hold $HOLD \
    --out $O/visits1 --target visits1 --epochs ${EPOCHS:-16} --evals 12 > $O/visits1.log 2>&1
  echo "visits1 exit $? ($(date +%T)): $(grep '^eval' $O/visits1.log | tail -1)"
fi
echo "done ($(date +%T))"
