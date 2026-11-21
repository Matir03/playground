#!/bin/bash
# 2026-11-21: Evaluate clean Tier-2 prior distillations (after fmut3_guided_queue.sh finishes):
#   Part 1: 4 x 128-game 800v matches vs gen1356 (t2clean_mix, t2clean_mix_a05, t2clean_deep, t2clean_head)
#   Part 2: 2 longer/tuned clean ablations (t2clean_mix_2500, t2clean_norm70) + 128-game 800v matches
#   Part 3: Seed-702 32k deep verdict for v_t2clean_mix_fvmut50 vs p16 & p16fvmut50
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537; A=$S/policy/analysis
PY=python/.venv/bin/python; BIN=$P/minions-engine.fmut2; BASE=$D/nets/gen1356
SPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:"
M=$P/t2pol_match; mkdir -p $M

while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/fmut3_guided_queue.sh"{f=1} END{exit !f}'; do sleep 30; done

run_match() { # tag net_dir
  [ -f $M/$1.done ] && return 0
  echo "--- match $1 vs gen1356 ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "${SPEC}$2" --b "${SPEC}$BASE" \
    --n1 800 --pairs 64 --threads 24 --seed 20261121 --opening-turns 2 --even-bid \
    --game-log $M/$1.jsonl 2>&1 | tee $M/$1.log | grep -E '^A score|rror' | sed "s/^/  $1: /" && touch $M/$1.done
}

echo "=== Part 1: 4 x 128-game 800v matches of clean t2 distillations vs gen1356 ($(date +%T))"
for tag in t2clean_mix t2clean_mix_a05 t2clean_deep t2clean_head; do
  run_match "$tag" "$P/nets/gen1356_$tag"
done

echo "=== Part 2: Longer / higher-normal-weight clean ablations ($(date +%T))"
TRAIN_DEEP="$P/deept2/train/deep $P/deept2_fvmut50/train/deep"
HOLD_DEEP="$P/deept2/hold/deep"
NORM_TR="$D/data/gen1354 $D/data/gen1355 $D/data/gen1356"
NORM_HO="$D/data/gen1365"

if [ ! -f $P/pdistill/t2clean_mix_2500/t2.pt ]; then
  echo "--- train t2clean_mix_2500 ($(date +%T))"
  $PY python/minions_policy_distill.py \
    --base $BASE --train $TRAIN_DEEP --hold $HOLD_DEEP \
    --normal-t2 $NORM_TR --normal-t2-hold $NORM_HO --normal-t2-frac 0.5 \
    --no-t1 --w-rnode 0 --min-cell-support 2 --stage-balance \
    --kl-base 0.15 --blocks-lr-scale 0.5 --lr 3e-4 --steps 2500 --evals 5 \
    --out $P/pdistill/t2clean_mix_2500 > $P/pdistill/t2clean_mix_2500.log 2>&1
  tail -n 3 $P/pdistill/t2clean_mix_2500.log
fi
$PY python/export_hybrid_t2.py --base $BASE --distill $P/pdistill/t2clean_mix_2500/t2.pt --out $P/nets/gen1356_t2clean_mix_2500 --swap-logit --logit-temp 1.0 --logit-alpha 1.0
run_match t2clean_mix_2500 $P/nets/gen1356_t2clean_mix_2500

if [ ! -f $P/pdistill/t2clean_norm70/t2.pt ]; then
  echo "--- train t2clean_norm70 ($(date +%T))"
  $PY python/minions_policy_distill.py \
    --base $BASE --train $TRAIN_DEEP --hold $HOLD_DEEP \
    --normal-t2 $NORM_TR --normal-t2-hold $NORM_HO --normal-t2-frac 0.7 \
    --no-t1 --w-rnode 0 --min-cell-support 2 --stage-balance \
    --kl-base 0.10 --blocks-lr-scale 0.25 --lr 3e-4 --steps 1500 --evals 5 \
    --out $P/pdistill/t2clean_norm70 > $P/pdistill/t2clean_norm70.log 2>&1
  tail -n 3 $P/pdistill/t2clean_norm70.log
fi
$PY python/export_hybrid_t2.py --base $BASE --distill $P/pdistill/t2clean_norm70/t2.pt --out $P/nets/gen1356_t2clean_norm70 --swap-logit --logit-temp 1.0 --logit-alpha 1.0
run_match t2clean_norm70 $P/nets/gen1356_t2clean_norm70

echo "=== Part 3: Seed-702 32k deep verdict for v_t2clean_mix_fvmut50 ($(date +%T))"
VO=$P/verdict_t2clean; mkdir -p $VO
if [ ! -f $P/repeat_deep_v_t2clean_mix_fvmut50/run2/DONE ]; then
  RUNS=2 TAG=v_t2clean_mix_fvmut50 NET=$P/nets/gen1356_t2clean_mix BP=16 EXTRA="--frac-visits 2 --frac-temp 1 --mutant-p 0.5" PWC=16 RBIN=$BIN \
    bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_v_t2clean_mix_fvmut50_run2.log 2>&1
fi
python3 $A/verdict_pool.py $VO \
  $P/repeat_deep_v_{p16,p16fvmut50,t2clean_mix_fvmut50}/run2 || exit 1
if [ ! -f $VO/posts.done ]; then
  $D/bin/minions-engine.cycle lattice-pick \
    --spec "pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1:vprior=100:$BASE" \
    --positions $VO/posts.bin --first 0 --count 99999 --threads 6 --inflight 32 \
    --checkpoints 4000,16000,32000 --out $VO/posts.jsonl --refs $VO/posts.refs.bin \
    > $VO/posts.log 2>&1 && touch $VO/posts.done
fi
python3 $A/verdict_an.py $VO
echo "done ($(date +%T))"
