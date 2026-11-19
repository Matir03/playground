#!/bin/bash
# 2026-11-19 (replicability is not quality): one 32k run per search arm from the same pool (first_turns.jsonl: each
# position and the played turn's resulting position), then deep verdicts on the arms' differing picks (verdict.sh).
cd /home/matir/playground; P=data/models/minions/lattice537/policy
for spec in "v_p16:16::16" "v_p16wopt:16:--widen-option:16" "v_p16wopt_pw1:16:--widen-option:1" "v_p16ww25:16:--widen-weight 0.25:16"; do
  IFS=: read -r tag bp extra pwc <<< "$spec"
  echo "=== $tag ($(date +%T))"
  RUNS=1 TAG=$tag BP=$bp EXTRA="$extra" PWC=$pwc RBIN=$P/minions-engine.ft bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_$tag.log 2>&1
  echo "$tag: $(wc -l < $P/repeat_deep_$tag/run1/first_turns.jsonl) first turns"
done
[ -x scripts/minions/lattice537/policy/verdict.sh ] && bash scripts/minions/lattice537/policy/verdict.sh
echo "done ($(date +%T))"
