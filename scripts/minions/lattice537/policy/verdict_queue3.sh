#!/bin/bash
# 2026-11-19 queue3: + single-commitment mutant widenings (--mutant-p, user) at 0.25 / 0.5 and with fv 2; verdict_queue.sh plus the user's pi'-fractional visits (--frac-visits: a widening is visited at once,
# its sample worth min(1, pi'(c) n_parent) visits, raised on every parent visit until 1), pi' = energy head softmax
# (fv 2) at temp 1 and 0.5. All arms on minions-engine.fv (a superset of .ft). Then the deep verdicts.
cd /home/matir/playground; P=data/models/minions/lattice537/policy
while ps -eo args | grep -q "^bash scripts/minions/lattice537/policy/repeat_deep.sh"; do sleep 30; done
for spec in "v_p16:16::16" "v_p16wopt:16:--widen-option:16" "v_p16wopt_pw1:16:--widen-option:1" "v_p16ww25:16:--widen-weight 0.25:16" \
            "v_p16fv:16:--frac-visits 2 --frac-temp 1:16" "v_p16fvt05:16:--frac-visits 2 --frac-temp 0.5:16" \
            "v_p16mut25:16:--mutant-p 0.25:16" "v_p16mut50:16:--mutant-p 0.5:16" "v_p16fvmut50:16:--frac-visits 2 --frac-temp 1 --mutant-p 0.5:16"; do
  IFS=: read -r tag bp extra pwc <<< "$spec"
  [ -f $P/repeat_deep_$tag/run1/DONE ] && continue
  echo "=== $tag ($(date +%T))"
  RUNS=1 TAG=$tag BP=$bp EXTRA="$extra" PWC=$pwc RBIN=$P/minions-engine.mut bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_$tag.log 2>&1
  echo "$tag: $(wc -l < $P/repeat_deep_$tag/run1/first_turns.jsonl) first turns"
done
bash scripts/minions/lattice537/policy/verdict.sh
echo "done ($(date +%T))"
