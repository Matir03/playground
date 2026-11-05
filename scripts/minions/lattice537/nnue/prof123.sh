#!/bin/bash
# prof123: where does a single game's CPU go once CUDA graphs make the GPU cheap (sgq122: 3200 visits, 64 in flight: 1.6 s per turn, 0.6 s
# eval)? perf flat profile (no call graph) of one pair, 3200 p16 tail .95, in flight 64, graphs on.
cd /home/matir/playground
while pgrep -x sgq122.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95:vprior=100:$G"
LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 900 perf record -F 499 -o $O/prof123.data -- $O/minions-engine.evs steps-match \
  --a "$P" --b "$P" --n1 3200 --pairs 1 --threads 1 --seed 777 --lattice-inflight 64 --openings $D/openings_even256.bin --even-bid --game-log $O/prof123.jsonl > $O/prof123.log 2>&1
perf report -i $O/prof123.data --no-children --sort symbol --stdio 2>/dev/null | grep -v "^#" | grep -v "^$" | head -40 > $O/prof123.txt
echo "$(date +%H:%M) prof123 done: top $(head -8 $O/prof123.txt | awk '{printf "%s %s; ", $1, $NF}')" >> $R
