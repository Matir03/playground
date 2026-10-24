#!/bin/bash
# ABBA-ordered throughput comparison of eval configs (args: "name|flags" ...).
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/steps
BIN=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad/target-dev/release/minions-engine
NET=$D/nets/gen0/value.onnx
run() { # name flags...
  local name=$1; shift
  tmp=$D/study/sp_cfg; rm -rf $tmp
  timeout -s INT ${SECS:-130} $BIN steps-selfplay --out $tmp --onnx $NET --heads 32 --expansions 6000 --move-secs 30 --target-records 100000000 --seed 7 "$@" > $D/study/bs_$name.log 2>&1
  rm -rf $tmp
  echo "$name: $(grep '^\[' $D/study/bs_$name.log | tail -1 | grep -o 'expansions [0-9]*/s evals [0-9]*/s') ($(grep '^\[' $D/study/bs_$name.log | tail -1 | grep -o 'expand [0-9]*% eval [0-9]*%'))"
  sleep 20
}
# warm the TRT engines for new shapes
SECS=60 run warm --workers 16 --batcher 1 >/dev/null
for order in "$@"; do
  for arm in $order; do
    case $arm in
      A) run A --workers 8 --sessions 8 ;;
      B) run B --workers 16 --batcher 2 ;;
      C) run C --workers 24 --batcher 2 ;;
      D) run D --workers 16 --batcher 1 ;;
      E) run E --workers 24 --batcher 1 ;;
      F) run F --workers 32 --batcher 1 ;;
      G) run G --workers 32 --batcher 2 ;;
      H) run H --workers 48 --batcher 2 ;;
    esac
  done
done
