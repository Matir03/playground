#!/bin/bash
# After deep_t2.sh: deep-tree policy distillation runs, sharpening read-outs only (user 2026-11-17). Training: the
# 11-15 deep-night groups (tier 1 only) + deept2/train (both tiers); held out: deept2/hold (other games).
cd /home/matir/playground
D=data/models/minions/lattice537; P=$D/policy; O=$P/pdistill; mkdir -p $O
while ps -eo args | grep -q "^bash scripts/minions/lattice537/policy/deep_t2.sh"; do sleep 60; done
TRAIN="$P/deepnight/run/deep $P/deept2/train/deep"; HOLD="$P/deept2/hold/deep"
for v in "visits:visits" "visits1:visits1"; do
  name=${v%%:*}; tgt=${v##*:}
  [ -f $O/$name/run.json ] && continue
  echo "=== $name ($(date +%T))"
  MINIONS_N=7 python/.venv/bin/python python/minions_policy_distill.py --base $D/nets/gen1356 --train $TRAIN --hold $HOLD \
    --out $O/$name --target $tgt --epochs ${EPOCHS:-16} --evals 12 > $O/$name.log 2>&1
  echo "$name exit $? ($(date +%T)): $(grep '^eval' $O/$name.log | tail -1)"
done
echo "done ($(date +%T))"
