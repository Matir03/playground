#!/bin/bash
# Distill the overnight deep policy games (32k visits, p=16, keep-tree) into the energy head (2026-11-15): energy-only
# fine-tunes from gen 1356 on policy/deepnight/run/deep/t1e with targets visits and visits1, read-outs, then each
# energy as the tier-1 prior vs gen 1356 uniform (128 games, 800 visits, production engine env). Waits for deep_night.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/distill; mkdir -p $O; S=scripts/minions/lattice537
PY=python/.venv/bin/python; BASE=$D/nets/gen1356; DATA=$D/policy/deepnight/run/deep
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' $S/start_cycle.sh)
while ps -eo args | grep -q "^/bin/bash scripts/minions/lattice537/policy/deep_night.sh"; do sleep 60; done
echo "deep data: $(ls $DATA/t1e | wc -l) chunks, $(du -sh $DATA/t1e | cut -f1)"
for tgt in visits visits1; do
  if [ ! -f $O/e_$tgt/tier2.onnx ]; then
    echo "=== train $tgt ($(date +%T))"
    $PY python/minions_lattice_learner.py --data $DATA --t1 $BASE/net.pt --t1-arch pos:96x8 --init $BASE/t2.pt --arch 96x6 \
      --out $O/e_$tgt.tmp --lview --t1-node --cdf --cdf2 --value-loss mse --energy-only --energy-weight 1.0 \
      --energy-min-group-visits 8000 --energy-target $tgt --epochs ${DEEP_EPOCHS:-8} --lr 1e-3 --seed 77 > $O/e_$tgt.train.log 2>&1 \
      || { echo "$tgt: training failed"; tail -5 $O/e_$tgt.train.log; continue; }
    rm -rf $O/e_$tgt; cp -r $BASE $O/e_$tgt; rm -rf $O/e_$tgt/tier2*.trt_cache
    cp $O/e_$tgt.tmp/t2.pt $O/e_$tgt.tmp/tier2.onnx $O/e_$tgt/
  fi
  echo "$tgt before: $(grep '^holdout before' $O/e_$tgt.train.log | grep -o '"e_[a-z0-9_]*": [-0-9.e]*' | tr '\n' ' ')"
  echo "$tgt after:  $(grep '^holdout after' $O/e_$tgt.train.log | grep -o '"e_[a-z0-9_]*": [-0-9.e]*' | tr '\n' ' ')"
done
SP="pw=16/0.5:quickp:"; T1X="t1x=bp=inf+rp=0.25+rl=2+take=1:"
for arm in visits visits1; do
  [ -f $O/e_$arm/tier2.onnx ] || continue
  echo "=== match $arm energy prior vs gen 1356 uniform ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $D/bin/minions-engine.cycle steps-match --a "${SP}energy:${T1X}$O/e_$arm" --b "${SP}${T1X}vprior=100:$BASE" \
    --pairs 64 --n1 800 --threads 24 --seed 141119 --opening-turns 2 --even-bid --game-log $O/m_$arm.jsonl 2>&1 | grep -E '^A score|rror' | sed "s/^/  $arm: /"
done
echo "done ($(date +%T))"
