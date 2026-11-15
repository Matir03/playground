#!/bin/bash
# Policy experiment, step 3 (2026-11-14): near-duplicate turns split a plan's visits (two searches' top turns are
# the same plan within 2 cells only ~half the time). Self-play from gen 1356 with LATGEN_ENERGY_SMOOTH=2 (each
# child's visits beyond the first pooled over siblings within 2 cells), then energy-only fine-tunes on that data
# with targets smooth vs visits1 (same data), plan-family read-outs, and each energy as the tier-1 prior vs gen
# 1356 with the uniform prior (128 games, 800 visits).
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/smooth; mkdir -p $O
PY=python/.venv/bin/python; S=scripts/minions/lattice537; BASE=$D/nets/gen1356
export PW_C=16 PW_ALPHA=0.5
source <(grep '^export' $S/start_cycle.sh)
SEARCH_FLAGS="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
if [ ! -f $O/data/DONE ]; then
  cp $D/openings_std1.bin $O/pool.bin; rm -rf $O/data
  echo "=== self-play with smoothed targets ($(date +%T))"
  LATGEN_ENERGY_SMOOTH=2 $D/policy/minions-engine.sm lattice-gen --out $O/data --onnx $BASE --secs ${SMOOTH_SECS:-900} --start-turn-mean 10 --seed 1414 \
    --pool $O/pool.bin --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 $GEN_FLAGS $SEARCH_FLAGS > $O/gen.log 2>&1
  touch $O/data/DONE
fi
SP="pw=16/0.5:quickp:"; T1X="t1x=bp=inf+rp=0.25+rl=2+take=1:"
for tgt in smooth visits1; do
  if [ ! -f $O/e_$tgt/tier2.onnx ]; then
    echo "=== train $tgt ($(date +%T))"
    $PY python/minions_lattice_learner.py --data $O/data --t1 $BASE/net.pt --t1-arch pos:96x8 --init $BASE/t2.pt --arch 96x6 \
      --out $O/e_$tgt.tmp --lview --t1-node --cdf --cdf2 --value-loss mse --energy-only --energy-weight 1.0 \
      --energy-min-group-visits 800 --energy-target $tgt --epochs ${SMOOTH_EPOCHS:-2} --lr 1e-3 --seed 77 > $O/e_$tgt.train.log 2>&1 \
      || { echo "$tgt: training failed"; tail -5 $O/e_$tgt.train.log; continue; }
    rm -rf $O/e_$tgt; cp -r $BASE $O/e_$tgt; rm -rf $O/e_$tgt/tier2*.trt_cache
    cp $O/e_$tgt.tmp/t2.pt $O/e_$tgt.tmp/tier2.onnx $O/e_$tgt/
  fi
  echo "$tgt before: $(grep '^holdout before' $O/e_$tgt.train.log | grep -o '"e_[a-z0-9_]*": [-0-9.e]*' | tr '\n' ' ')"
  echo "$tgt after:  $(grep '^holdout after' $O/e_$tgt.train.log | grep -o '"e_[a-z0-9_]*": [-0-9.e]*' | tr '\n' ' ')"
done
for arm in smooth visits1; do
  echo "=== match $arm energy prior vs gen 1356 uniform prior ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $D/bin/minions-engine.cycle steps-match --a "$SP${T1X/t1x=/energy:t1x=}$O/e_$arm" --b "$SP${T1X}vprior=100:$BASE" \
    --pairs ${PAIRS:-64} --n1 800 --threads 24 --seed 141116 --opening-turns 2 --even-bid --game-log $O/m_$arm.jsonl 2>&1 \
    | grep -E '^A score|rror' | sed "s/^/  $arm: /"
done
echo "done ($(date +%T))"
