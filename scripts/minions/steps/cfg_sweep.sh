#!/bin/bash
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/steps
BIN=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad/target-dev/release/minions-engine
NET=$D/nets/gen0/value.onnx
for cfg in "8 2" "8 8" "12 12" "16 16" "16 4"; do
  set -- $cfg
  tmp=$D/study/sp_cfg; rm -rf $tmp
  timeout -s INT 130 $BIN steps-selfplay --out $tmp --onnx $NET --workers $1 --sessions $2 --heads 32 --expansions 6000 --move-secs 30 --target-records 100000000 --seed 7 > $D/study/cfg_$1_$2.log 2>&1
  rm -rf $tmp
  echo "workers $1 sessions $2: $(grep '^\[' $D/study/cfg_$1_$2.log | tail -1 | grep -o 'expansions [0-9]*/s evals [0-9]*/s') ($(grep '^\[' $D/study/cfg_$1_$2.log | tail -1 | grep -o 'select.*backup [0-9]*%'))"
done
