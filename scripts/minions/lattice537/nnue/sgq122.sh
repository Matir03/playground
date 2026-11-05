#!/bin/bash
# sgq122: the single-game table WITH CUDA graphs (LATTICE_CUDA_GRAPH=1; sgq119/evs121 had none). p16, tail .95, 1 pair 1 thread seed 777,
# 1600 / 3200 / 6400 visits x in flight 16 / 32 / 64 / 128 / 256; first-4-turn s/turn and the eval share.
cd /home/matir/playground
while pgrep -x evs121.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95:vprior=100:$G"
for nv in 1600 3200 6400; do
  for inf in 16 32 64 128 256; do
    tag=q122_n${nv}_if$inf
    LATTICE_CUDA_GRAPH=1 STEPS_SLOW_DUMP=$O/hang112/slow122:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 1800 $O/minions-engine.evs steps-match \
      --a "$P" --b "$P" --n1 $nv --pairs 2 --threads 1 --seed 777 --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
    echo "$(date +%H:%M) sgq122 graphs, single game p16 tail.95 visits $nv in flight $inf: first-4-turn $(python3 $S/nnue/early_spt.py 4 $O/$tag.jsonl | grep -o '[0-9.]* s/turn over [0-9]*') | $(python3 $S/nnue/t1diag.py 4 $O/$tag.jsonl | head -1 | awk '{printf "secs %s eval_secs %s calls %s", $25, $21, $19}')" >> $R
  done
done
echo "$(date +%H:%M) sgq122 done" >> $R
