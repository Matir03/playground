#!/bin/bash
# 2026-11-19: GPU saturation (user: enough mutant visits to saturate the GPU): searches per 10 min at 32k for p16,
# mut50, fv+mut50 at 8 trees x 16 in flight and 8 x 64, GPU busy sampled. After verdict_rep.sh.
cd /home/matir/playground; P=data/models/minions/lattice537/policy
while ps -eo args | grep -q "^bash scripts/minions/lattice537/policy/verdict_rep.sh"; do sleep 60; done
for infl in 16 64; do
  for spec in "p16:" "mut50:--mutant-p 0.5" "fvmut50:--frac-visits 2 --frac-temp 1 --mutant-p 0.5"; do
    IFS=: read -r tag extra <<< "$spec"; tag=tp_${tag}_i$infl
    ( for i in $(seq 1 40); do sleep 15; timeout -k 5 20 nvidia-smi.exe --query-gpu=utilization.gpu,power.draw --format=csv,noheader 2>/dev/null | tail -1; done > $P/$tag.gpu ) &
    RUNS=1 SECS=600 TAG=$tag BP=16 EXTRA="$extra" INFL=$infl RBIN=$P/minions-engine.mut bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_$tag.log 2>&1
    wait
    echo "$tag: $(wc -l < $P/repeat_deep_$tag/run1/first_turns.jsonl) searches; gpu $(awk -F, '{u+=$1; n++} END {printf "%.0f%%", u/n}' $P/$tag.gpu)"
  done
done
echo "done ($(date +%T))"
