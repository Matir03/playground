#!/bin/bash
# 2026-11-18: rerun of the p16wopt distill. The first one (wopt_queue.sh, 11-17 22:29) kept --min-group-visits 8000, sized
# for 32k-visit p=16 groups: wopt roots carry ~6k proper visits, so it kept 915 train / 294 held-out groups (~15%, the
# high-carry kept trees). Threshold 1000 here.
cd /home/matir/playground
D=data/models/minions/lattice537; P=$D/policy; O=$P/pdistill
MINIONS_N=7 python/.venv/bin/python python/minions_policy_distill.py --base $D/nets/gen1356 --train $P/deept2_wopt/train/deep \
  --hold $P/deept2_wopt/hold/deep --out $O/wopt_visits --target visits --epochs ${EPOCHS:-8} --evals 8 --min-group-visits ${MINV:-1000} \
  > $O/wopt_visits.log 2>&1
echo "exit $? ($(date +%T)): $(grep '^eval' $O/wopt_visits.log | tail -1)"
