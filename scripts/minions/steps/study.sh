#!/bin/bash
# Net study: fit (holdout on gen0) vs speed (end-to-end self-play) vs greedy strength (vs old:).
# Usage: study.sh <epochs> <arch>...
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/steps
EP=$1; shift
BIN=./target/release/minions-engine
PY=python/.venv/bin/python
for arch in "$@"; do
  tag=$(echo "$arch" | tr ':,' '_-')
  out=$D/study/$tag
  echo "=== $arch ($(date +%T))"
  if [ ! -f $out/meta.json ]; then
    $PY python/minions_steps_learner.py --data $D/data/gen0 --arch "$arch" --out $out --epochs $EP > $out.train.log 2>&1 || { echo "train failed"; tail -5 $out.train.log; continue; }
  fi
  $PY -c "import json;m=json.load(open('$out/meta.json'));h=m['holdout'];print(f\"fit: params {m['params']} holdout mse {h['mse']:.5f} mae {h['mae']:.4f} r {h['r']:.4f} bce+ {h['bce_excess']:.5f} (prior mse {m['prior_mse']:.5f}) train {m['train_seconds']:.0f}s\")"
  if [[ $arch == mlp:* ]]; then ev=$out/mlp.bin; wk=10; else ev=$out/value.onnx; wk=8; fi
  tmp=$D/study/sp_$tag; rm -rf $tmp
  # Warm-up (TRT engine build) then a measured window.
  timeout -s INT 150 $BIN steps-selfplay --out $tmp --onnx $ev --workers $wk --heads 32 --expansions 6000 --move-secs 30 --target-records 100000000 --seed 7 > $out.speed.log 2>&1
  rm -rf $tmp
  echo "speed: $(grep '^\[' $out.speed.log | tail -1 | grep -o 'expansions [0-9]*/s evals [0-9]*/s' ) ($(grep '^\[' $out.speed.log | tail -1 | grep -o 'select.*backup [0-9]*%'))"
  timeout 1800 $BIN steps-match --a $ev --b old:$D/oldnet --pairs 50 --seed 11 > $out.match.log 2>&1
  echo "vs old (greedy): $(grep -E 'A score' $out.match.log) | $(grep 'first seat' $out.match.log)"
done
