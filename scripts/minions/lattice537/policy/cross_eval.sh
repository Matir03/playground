#!/bin/bash
# 2026-11-18: which deep targets transfer? Read out each distilled head on the OTHER search's held-out games:
#   visits (old p=16 data) on deept2_wopt/hold, wopt_visits (p16wopt) on deept2/hold. Base readouts are each run's epoch 0.
cd /home/matir/playground
D=data/models/minions/lattice537; P=$D/policy; O=$P/pdistill
while ps -eo args | grep -q "^python/.venv/bin/python python/minions_policy_distill.py"; do sleep 30; done
ev() {  # name init hold
  MINIONS_N=7 python/.venv/bin/python python/minions_policy_distill.py --base $D/nets/gen1356 --train $3 --hold $3 \
    --out $O/xeval_$1 --init $2 --eval-only --min-group-visits 1000 > $O/xeval_$1.log 2>&1
  echo "$1 exit $?: $(grep '^eval' $O/xeval_$1.log | tail -1)"
}
ev p16_on_wopt $O/visits $P/deept2_wopt/hold/deep
ev wopt_on_p16 $O/wopt_visits $P/deept2/hold/deep
echo "done ($(date +%T))"
