#!/bin/bash
# 2026-11-20: Step 3 — regenerate deep policy data with the replicated verdict winner
# (fv2 + mutant 0.5: R1 16k 0.653 #1, R2 32k 0.676 #1, pooled 16k #1), distill both tiers
# (--min-group-visits 1000), and cross-eval all three distilled heads (p16, p16wopt, fvmut50)
# across all three held-out sets.
cd /home/matir/playground
D=data/models/minions/lattice537; P=$D/policy; O=$P/pdistill
echo "=== deept2_fvmut50 ($(date +%T))"
B=$P/minions-engine.mut OUT=deept2_fvmut50 EXTRA="--frac-visits 2 --frac-temp 1 --mutant-p 0.5" \
  bash scripts/minions/lattice537/policy/deep_t2.sh || exit 1
echo "=== fvmut50_visits distill ($(date +%T))"
MINIONS_N=7 python/.venv/bin/python python/minions_policy_distill.py \
  --base $D/nets/gen1356 \
  --train $P/deept2_fvmut50/train/deep \
  --hold $P/deept2_fvmut50/hold/deep \
  --out $O/fvmut50_visits --target visits --epochs ${EPOCHS:-8} --evals 8 --min-group-visits 1000 \
  > $O/fvmut50_visits.log 2>&1
echo "fvmut50 distill exit $? ($(date +%T)): $(grep '^eval' $O/fvmut50_visits.log | tail -1)"
ev() {  # name init hold
  MINIONS_N=7 python/.venv/bin/python python/minions_policy_distill.py \
    --base $D/nets/gen1356 --train $3 --hold $3 \
    --out $O/xeval_$1 --init $2 --eval-only --min-group-visits 1000 > $O/xeval_$1.log 2>&1
  echo "xeval $1 exit $?: $(grep '^eval' $O/xeval_$1.log | tail -1)"
}
echo "=== cross-eval ($(date +%T))"
ev fvmut50_on_p16   $O/fvmut50_visits $P/deept2/hold/deep
ev fvmut50_on_wopt  $O/fvmut50_visits $P/deept2_wopt/hold/deep
ev p16_on_fvmut50   $O/visits         $P/deept2_fvmut50/hold/deep
ev wopt_on_fvmut50  $O/wopt_visits    $P/deept2_fvmut50/hold/deep
echo "done ($(date +%T))"
