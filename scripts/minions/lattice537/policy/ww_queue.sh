#!/bin/bash
# 2026-11-18 (user: fractional visits -- widenings are useful input but over-contribute as full visits): replication
# arms with --widen-weight (each widening sample = ww visits of evidence in means, power-mean/shrink weights, PW counts,
# PUCT counts and the visit-share targets). Compare with p16 (26% same top / 9.9% on the other's top), p16wopt
# (34.1 / 15.4) and p1wopt (34.5 / 9.6). Runs after pw_queue.sh.
cd /home/matir/playground; P=data/models/minions/lattice537/policy
while ps -eo args | grep -q "^bash scripts/minions/lattice537/policy/pw_queue.sh"; do sleep 30; done
for spec in "p16ww25:16:0.25" "p16ww10:16:0.1" "p1ww25:0:0.25"; do
  IFS=: read -r tag bp ww <<< "$spec"
  echo "=== $tag ($(date +%T))"
  TAG=$tag BP=$bp EXTRA="--widen-weight $ww" RBIN=$P/minions-engine.ww bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_$tag.log 2>&1
  tail -3 $P/repeat_deep_$tag.log
done
echo "done ($(date +%T))"
