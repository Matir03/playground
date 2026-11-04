#!/bin/bash
# Reuse probability 0.25 vs 0.5 (qprp2's rp=0.5, rl=2), take on both, 800 visits each (tput14: rp0.25 +8.5% t1 values,
# 3 runs each; equal visits isolates the search effect), seeds 9601/10011.
cd /home/matir/playground
while pgrep -x night71.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.take
R=$O/results.txt
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for sd in 10021 10031; do
  tag=g74_rp025_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night72 qprp2 rp0.25 vs rp0.5 (take), 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night72 done" >> $R
