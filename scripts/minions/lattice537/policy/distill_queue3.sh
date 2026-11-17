#!/bin/bash
# 2026-11-17 (user: is the 32k p=16 policy target winner's-cursed? compare p=1 means with widenings not counted as
# visits): after the running visits distill, three 32k replication tests (repeat_deep.sh), then the visits1 distill.
#   p16      production deep search (p=16 backup, widenings are visits)
#   p1wopt   plain means (--backup-p 0) + --widen-option (a widening is backed up only when a visit first chooses it)
#   p16wopt  control: p=16 + --widen-option (separates the backup from the widening count)
cd /home/matir/playground
D=data/models/minions/lattice537; P=$D/policy; O=$P/pdistill; W=$P/minions-engine.wopt
while ps -eo args | grep -q "^python/.venv/bin/python python/minions_policy_distill.py"; do sleep 60; done
for spec in "::" "p1wopt:0:--widen-option" "p16wopt:16:--widen-option"; do
  IFS=: read -r tag bp extra <<< "$spec"
  echo "=== repeat_deep ${tag:-p16} ($(date +%T))"
  if [ -z "$tag" ]; then bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep.log 2>&1; L=$P/repeat_deep.log
  else TAG=$tag BP=$bp EXTRA="$extra" RBIN=$W bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_$tag.log 2>&1; L=$P/repeat_deep_$tag.log; fi
  tail -12 $L
done
TRAIN="$P/deepnight/run/deep $P/deept2/train/deep"; HOLD="$P/deept2/hold/deep"
if [ ! -f $O/visits1/run.json ]; then
  echo "=== visits1 ($(date +%T))"
  MINIONS_N=7 python/.venv/bin/python python/minions_policy_distill.py --base $D/nets/gen1356 --train $TRAIN --hold $HOLD \
    --out $O/visits1 --target visits1 --epochs ${EPOCHS:-16} --evals 12 > $O/visits1.log 2>&1
  echo "visits1 exit $? ($(date +%T)): $(grep '^eval' $O/visits1.log | tail -1)"
fi
echo "done ($(date +%T))"
