#!/bin/bash
# Queue (2026-11-14): repeatability of root visit targets with fixed root widening (user's idea): the root takes K
# turns whose first values are free (--free-root-widen, root --pw-c K --pw-alpha 0), then 800 counted visits;
# interior widening as in production (16 / 0.5). Baseline on the same binary. Each: two 300 s runs + comparison.
cd /home/matir/playground; D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537/policy
while ps -eo args | grep -q "^/bin/bash scripts/minions/lattice537/policy/repeat_search.sh"; do sleep 20; done
export BIN=$P/minions-engine.frw
run() {  # run <tag> <env...>
  local tag=$1; shift
  mkdir -p $P/repeat_$tag
  env TAG=$tag "$@" bash $S/repeat_search.sh > $P/repeat_$tag/repeat.log 2>&1
  echo "== $tag: $(python3 $S/analysis/repeat_groups.py $P/repeat_$tag/run1 $P/repeat_$tag/run2 800 | tr '\n' ' ')"
}
{
  echo "== root40 (root pw_c 40, interior 16): $(python3 $S/analysis/repeat_groups.py $P/repeat_root40/run1 $P/repeat_root40/run2 400 | tr '\n' ' ')"
  run frw400 PW_C=400 PW_ALPHA=0 EXTRA="--pw-c-deep 16 --pw-alpha-deep 0.5 --free-root-widen"
  run frw1000 PW_C=1000 PW_ALPHA=0 EXTRA="--pw-c-deep 16 --pw-alpha-deep 0.5 --free-root-widen"
  run newbin
} > $P/queue2.out 2>&1
echo "queue2 done" >> $P/queue2.out
