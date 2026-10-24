#!/bin/bash
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
for x in 32 64; do
  ./target-ts/release/minions-engine steps-match --a pw=16/0.5:t1x=bp=inf:vprior=100:data/models/minions/lattice537/nets/gen1362 --b pw=16/0.5:t1x=bp=inf:vprior=100:data/models/minions/lattice537/nets/gen1362 --pairs 32 --n1 800 --threads 32 --seed 4321 --opening-turns 2 --even-bid     --lattice-inflight $x --lattice-inflight-b 16 --game-log data/models/minions/lattice537/deep/matchbench/str_if$x.jsonl > data/models/minions/lattice537/deep/matchbench/str_if$x.log 2>&1
  echo "if$x vs if16: $(grep '^A score' data/models/minions/lattice537/deep/matchbench/str_if$x.log)" >> data/models/minions/lattice537/deep/matchbench/results.txt
done
echo done4 >> data/models/minions/lattice537/deep/matchbench/results.txt
