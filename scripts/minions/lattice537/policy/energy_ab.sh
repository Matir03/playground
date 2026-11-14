#!/bin/bash
# Policy experiment (user 2026-11-14: "the policy experiment is way more important"). The energy head (tier-1
# policy over a turn start's children) trained alone from champion gen 1356 on gens 1357-1365's root groups
# (>= 800 visits) with three targets: visit shares (visits), visit shares without each child's first visit
# (visits1: that floor was ~half the target), Gumbel completed-Q (cq). Held-out read-outs (e_p_top etc.), then
# each energy as the tier-1 prior (energy:) vs gen 1356 with the cycle's uniform prior (vprior=100), 64 games
# at 800 visits, same seed for every arm. Arm "base": gen 1356's own energy head.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy; mkdir -p $O
PY=python/.venv/bin/python; BIN=$D/bin/minions-engine.cycle; S=scripts/minions/lattice537
BASE=$D/nets/gen1356
SP="pw=16/0.5:quickp:"; T1X="t1x=bp=inf,rp=0.25,rl=2,take=1:"
data=""; for g in $(seq 1357 1365); do data="$data $D/data/gen$g"; done
for tgt in ${ARMS:-visits1 cq visits}; do
  if [ ! -f $O/e_$tgt/tier2.onnx ]; then
    echo "=== train $tgt ($(date +%T))"
    $PY python/minions_lattice_learner.py --data $data --t1 $BASE/net.pt --t1-arch pos:96x8 --init $BASE/t2.pt --arch 96x6 \
      --out $O/e_$tgt.tmp --lview --t1-node --cdf --cdf2 --value-loss mse --energy-only --energy-weight 1.0 \
      --energy-min-group-visits 800 --energy-target $tgt --epochs ${EPOCHS:-2} --lr 1e-3 --seed 77 > $O/e_$tgt.train.log 2>&1 \
      || { echo "$tgt: training failed"; tail -5 $O/e_$tgt.train.log; continue; }
    # The energy is a tier-2 output: the test net is gen 1356 with this tier 2 (tier 1 stays bit-identical).
    rm -rf $O/e_$tgt; cp -r $BASE $O/e_$tgt; rm -rf $O/e_$tgt/tier2*.trt_cache
    cp $O/e_$tgt.tmp/t2.pt $O/e_$tgt.tmp/tier2.onnx $O/e_$tgt/
    cmp -s $O/e_$tgt.tmp/tier1.onnx $BASE/tier1.onnx && echo "  tier1.onnx identical to gen 1356" || echo "  WARNING: tier1.onnx differs"
  fi
  echo "$tgt before: $(grep '^holdout before' $O/e_$tgt.train.log | grep -o '"e_[a-z0-9_]*": [-0-9.e]*' | tr '\n' ' ')"
  echo "$tgt after:  $(grep '^holdout after' $O/e_$tgt.train.log | grep -o '"e_[a-z0-9_]*": [-0-9.e]*' | tr '\n' ' ')"
done
for arm in ${MATCH_ARMS:-visits1 cq base visits}; do
  net=$O/e_$arm; [ $arm = base ] && net=$BASE
  [ -f $net/tier2.onnx ] || continue
  echo "=== match $arm energy prior vs gen 1356 uniform prior ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$SP${T1X/t1x=/energy:t1x=}$net" --b "$SP${T1X}vprior=100:$BASE" \
    --pairs ${PAIRS:-32} --n1 800 --threads 24 --seed 141114 --opening-turns 2 --even-bid --game-log $O/m_$arm.jsonl 2>&1 \
    | grep -E '^A score|rror' | sed "s/^/  $arm: /"
done
echo "done ($(date +%T))"
