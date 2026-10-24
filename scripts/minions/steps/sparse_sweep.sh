#!/bin/bash
# ABBA: dense vs sparse input, 2 vs 3 runners (res 32x4 gen0 weights).
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/steps
BIN=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad/target-dev/release/minions-engine
N=$D/nets/gen0_sparse
run() { # name net flags...
  local name=$1 net=$2; shift 2
  tmp=$D/study/sp_cfg; rm -rf $tmp
  timeout -s INT ${SECS:-130} $BIN steps-selfplay --out $tmp --onnx $net --heads 32 --expansions 6000 --move-secs 30 --target-records 100000000 --seed 7 --workers 32 "$@" > $D/study/ss_$name.log 2>&1
  rm -rf $tmp
  echo "$name: $(grep '^\[' $D/study/ss_$name.log | tail -1 | grep -o 'expansions [0-9]*/s evals [0-9]*/s') ($(grep '^\[' $D/study/ss_$name.log | tail -1 | grep -o 'expand [0-9]*% eval [0-9]*%'))"
  sleep 20
}
SECS=70 run warm $N/value_sparse.onnx --batcher 1 >/dev/null
SECS=70 run warm2 $N/value.onnx --batcher 1 >/dev/null
for order in "$@"; do
  for arm in $order; do
    case $arm in
      G) run G $N/value.onnx --batcher 2 ;;
      S) run S $N/value_sparse.onnx --batcher 2 ;;
      T) run T $N/value_sparse.onnx --batcher 3 ;;
      U) run U $N/value.onnx --batcher 3 ;;
    esac
  done
done
