#!/bin/bash
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/steps
exec ./target/release/minions-engine steps-selfplay --out $D/data/gen0 --old-net $D/oldnet \
  --workers 8 --heads 32 --expansions 6000 --move-secs 30 --min-visits 20 \
  --target-records 3000000 --chunk-records 20000 --seed 100
