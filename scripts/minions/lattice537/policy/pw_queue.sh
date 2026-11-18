#!/bin/bash
# 2026-11-18: with --widen-option ~90% of the 32k budget goes to widenings (root proper visits ~3k). Does a smaller
# widening constant (more proper visits per budget) give sharper and still replicable targets? p16wopt replication arms
# at pw_c 4 and 1 (16 was run 11-17: same top 34.1%, mass on the other's top 15.4%).
cd /home/matir/playground; P=data/models/minions/lattice537/policy
for c in 4 1; do
  echo "=== p16wopt pw_c $c ($(date +%T))"
  TAG=p16wopt_pw$c BP=16 EXTRA=--widen-option PWC=$c bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_p16wopt_pw$c.log 2>&1
  tail -3 $P/repeat_deep_p16wopt_pw$c.log
done
echo "done ($(date +%T))"
