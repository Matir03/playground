#!/bin/bash
# 2026-11-17 16:00: the replication tests showed p=16 deep targets are mostly search-specific (same top 26%) and that not
# counting widenings as visits fixes most of it (p16wopt same top 34%, mass on the other search's top 15.4% vs 9.9%).
# Regenerate the deep policy data (hold + train, as deep_t2.sh) at p=16 + --widen-option, then distill it (visits).
cd /home/matir/playground
D=data/models/minions/lattice537; P=$D/policy; O=$P/pdistill
B=$P/minions-engine.wopt OUT=deept2_wopt EXTRA=--widen-option bash scripts/minions/lattice537/policy/deep_t2.sh
TRAIN="$P/deept2_wopt/train/deep"; HOLD="$P/deept2_wopt/hold/deep"
echo "=== wopt visits distill ($(date +%T))"
MINIONS_N=7 python/.venv/bin/python python/minions_policy_distill.py --base $D/nets/gen1356 --train $TRAIN --hold $HOLD \
  --out $O/wopt_visits --target visits --epochs ${EPOCHS:-8} --evals 8 > $O/wopt_visits.log 2>&1
echo "wopt distill exit $? ($(date +%T)): $(grep '^eval' $O/wopt_visits.log | tail -1)"
echo "done ($(date +%T))"
