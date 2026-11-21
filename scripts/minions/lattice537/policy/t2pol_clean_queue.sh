#!/bin/bash
# 2026-11-21: Clean Tier-2 prior distillation (after diagnosing 0.352/0.246/0.223 loss):
# Fixes 3 root causes from earlier pdistill runs:
#   1. BN running_mean/var corruption before step 0 (fixed in minions_policy_distill.py)
#   2. t1e + rnode gradients clobbering shared blocks.0..5 (--no-t1 --w-rnode 0 --blocks-lr-scale)
#   3. 75% Fates / 1-choice cell dilution + root-only shift (--min-cell-support 2 --stage-balance + normal gen1354..1356/t2 mix + KL anchor)
# Trains 3 clean ablations (~2-3 min each on GPU), exports zero-value-drift hybrid tier2.onnx,
# and runs 128-game 800v matches vs gen1356 (~3 min each). Total ~20 min.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7
D=data/models/minions/lattice537; P=$D/policy; PY=python/.venv/bin/python
while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/t2pol_queue.sh"{f=1} END{exit !f}'; do sleep 20; done

echo "=== Part 1: Clean Tier-2 prior distillation ($(date +%T))"
TRAIN_DEEP="$P/deept2/train/deep $P/deept2_fvmut50/train/deep"
HOLD_DEEP="$P/deept2/hold/deep"
NORM_TR="$D/data/gen1354 $D/data/gen1355 $D/data/gen1356"
NORM_HO="$D/data/gen1365"

if [ ! -f $P/pdistill/t2clean_mix/t2.pt ]; then
  echo "--- train t2clean_mix ($(date +%T))"
  $PY python/minions_policy_distill.py \
    --base $D/nets/gen1356 \
    --train $TRAIN_DEEP --hold $HOLD_DEEP \
    --normal-t2 $NORM_TR --normal-t2-hold $NORM_HO --normal-t2-frac 0.5 \
    --no-t1 --w-rnode 0 --min-cell-support 2 --stage-balance \
    --kl-base 0.25 --blocks-lr-scale 0.25 --lr 3e-4 --steps 1000 --evals 5 \
    --out $P/pdistill/t2clean_mix > $P/pdistill/t2clean_mix.log 2>&1
  tail -n 3 $P/pdistill/t2clean_mix.log
fi

if [ ! -f $P/pdistill/t2clean_deep/t2.pt ]; then
  echo "--- train t2clean_deep ($(date +%T))"
  $PY python/minions_policy_distill.py \
    --base $D/nets/gen1356 \
    --train $TRAIN_DEEP --hold $HOLD_DEEP \
    --normal-t2-hold $NORM_HO \
    --no-t1 --w-rnode 0 --min-cell-support 2 --stage-balance \
    --kl-base 0.25 --blocks-lr-scale 0.25 --lr 3e-4 --steps 1000 --evals 5 \
    --out $P/pdistill/t2clean_deep > $P/pdistill/t2clean_deep.log 2>&1
  tail -n 3 $P/pdistill/t2clean_deep.log
fi

if [ ! -f $P/pdistill/t2clean_head/t2.pt ]; then
  echo "--- train t2clean_head ($(date +%T))"
  $PY python/minions_policy_distill.py \
    --base $D/nets/gen1356 \
    --train $TRAIN_DEEP --hold $HOLD_DEEP \
    --normal-t2 $NORM_TR --normal-t2-hold $NORM_HO --normal-t2-frac 0.5 \
    --no-t1 --w-rnode 0 --min-cell-support 2 --stage-balance \
    --kl-base 0.1 --blocks-lr-scale 0.0 --lr 1e-3 --steps 1000 --evals 5 \
    --out $P/pdistill/t2clean_head > $P/pdistill/t2clean_head.log 2>&1
  tail -n 3 $P/pdistill/t2clean_head.log
fi

echo "=== Part 2: Export zero-value-drift hybrid tier2.onnx ($(date +%T))"
$PY python/export_hybrid_t2.py --base $D/nets/gen1356 --distill $P/pdistill/t2clean_mix/t2.pt  --out $P/nets/gen1356_t2clean_mix  --swap-logit --logit-temp 1.0 --logit-alpha 1.0
$PY python/export_hybrid_t2.py --base $D/nets/gen1356 --distill $P/pdistill/t2clean_mix/t2.pt  --out $P/nets/gen1356_t2clean_mix_a05 --swap-logit --logit-temp 1.0 --logit-alpha 0.5
$PY python/export_hybrid_t2.py --base $D/nets/gen1356 --distill $P/pdistill/t2clean_deep/t2.pt --out $P/nets/gen1356_t2clean_deep --swap-logit --logit-temp 1.0 --logit-alpha 1.0
$PY python/export_hybrid_t2.py --base $D/nets/gen1356 --distill $P/pdistill/t2clean_head/t2.pt --out $P/nets/gen1356_t2clean_head --swap-logit --logit-temp 1.0 --logit-alpha 1.0

echo "=== Part 3: 128-game 800v matches vs gen1356 ($(date +%T))"
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh); export LATTICE_CUDA_GRAPH=1
BIN=$P/minions-engine.fmut2; S=scripts/minions/lattice537; BASE=$D/nets/gen1356
SPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:"
M=$P/t2pol_match; mkdir -p $M

for tag in t2clean_mix t2clean_mix_a05 t2clean_deep t2clean_head; do
  [ -f $M/$tag.done ] && continue
  echo "--- match $tag vs gen1356 ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "${SPEC}$P/nets/gen1356_$tag" --b "${SPEC}$BASE" \
    --n1 800 --pairs 64 --threads 24 --seed 20261121 --opening-turns 2 --even-bid \
    --game-log $M/$tag.jsonl 2>&1 | tee $M/$tag.log | grep -E '^A score|rror' | sed "s/^/  $tag: /" && touch $M/$tag.done
done

echo "done ($(date +%T))"
