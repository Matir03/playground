#!/bin/bash
# pl172 (2026-11-09): pl171 with a PERSISTENT rayon pool for plat (pl171: spawn/join per pass ate the gain); plat 0/8/16 twice, 2 pairs.
# (lattice steps on W threads; 'no faster' on 11-05 when the root dominated and clocks were governed): serial single game, 3200,
# 64 in flight, plat 0 / 4 / 8 / 0.
cd /home/matir/playground
while pgrep -x pl171.sh > /dev/null; do sleep 10; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.pool
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
export LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1 LATTICE_EVICT=1
for w in 0 8 16 0b 8b 16b; do
  if [ ${w%b} = 0 ]; then P="$base:vprior=100:$G"; else P="${base}+plat=${w%b}:vprior=100:$G"; fi
  tag=pl172_$w
  timeout 1200 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 --pairs 2 --threads 1 --seed 4801 --lattice-inflight 64 --lattice-inflight-b 64 \
    --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  n=$(python3 -c "import json,sys; print(sum(len(json.loads(l)['turns']) for l in open(sys.argv[1])))" $O/$tag.jsonl)
  s=$(grep '^A score' $O/$tag.log | grep -o 'in [0-9]*s' | tr -dc 0-9)
  echo "$(date +%H:%M) pl172 plat $w: ${s}s / $n searches = $(echo "scale=3; $s / $n" | bc) s/search | $(grep -a -c -i panick $O/$tag.log) panics" >> $R
done
