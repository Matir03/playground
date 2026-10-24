#!/bin/bash
# The Minions UI server with the lattice seat on gen 1356 (the deep run's net and spec), so the
# lattice panel can re-open the saved deep trees (/latapi/deep). Vite (playground-web.service) proxies it.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
exec ./target-dev/release/minions-engine serve --addr 127.0.0.1:7105 \
  --net-dir data/models/minions/live --search-config data/models/minions/live/search.json --ep trt --fp16 \
  --lattice-net data/models/minions/lattice537/nets/gen1356 --lattice-n1 800 --lattice-inflight 8 \
  > data/models/minions/lattice537/deep/ui_serve.log 2>&1
