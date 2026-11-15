#!/bin/bash
# Queue (2026-11-14): repeatability with children matched by resulting position (LATGEN_ROOT_DUMP): production
# widening and 1000 free root turns, on minions-engine.frw2.
cd /home/matir/playground; D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537/policy
until grep -q "queue2 done" $P/queue2.out 2>/dev/null; do sleep 20; done
export RBIN=$P/minions-engine.frw2 LATGEN_ROOT_DUMP=1
run() {
  local tag=$1 mv=$2; shift 2
  mkdir -p $P/repeat_$tag
  env TAG=$tag "$@" bash $S/repeat_search.sh > $P/repeat_$tag/repeat.log 2>&1
  echo "== $tag: $(python3 $S/analysis/repeat_dump.py $P/repeat_$tag/run1 $P/repeat_$tag/run2 $mv)"
}
{
  run dpos_base 400
  run dpos_frw1000 800 PW_C=1000 PW_ALPHA=0 EXTRA="--pw-c-deep 16 --pw-alpha-deep 0.5 --free-root-widen"
} > $P/queue3.out 2>&1
echo "queue3 done" >> $P/queue3.out
