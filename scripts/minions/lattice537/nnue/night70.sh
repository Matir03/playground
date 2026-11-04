#!/bin/bash
# Sanity of take-on-arrival (2026-11-03): qprp2 with take (default now, + arrival takes) vs qprp2 take=0, 800 each,
# seeds 9601/10011 (take vs plain was 0.500 over 256 on 10-30).
cd /home/matir/playground
while pgrep -x tput12.sh > /dev/null || pgrep -x run32kq.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.take
R=$O/results.txt
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+take=0:vprior=100:$G"
for sd in 9601 10011; do
  tag=g73_take_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night70 qprp2 take(+arrival) vs take=0, 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night70 done" >> $R
