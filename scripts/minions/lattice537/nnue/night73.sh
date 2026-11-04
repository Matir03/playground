#!/bin/bash
# No hand-off (t1x nh=1: plan-unknown queries end unknown instead of a 1000-node atomic search; tput47 +5.3% new t1
# turns, ~0.1% of witnesses lost) vs production (cycle config: qprp2 with rp 0.25, take), 800 visits each = the
# legality effect alone; 4 seeds x 64 games.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.nh
R=$O/results.txt
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+nh=1:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+nh=0:vprior=100:$G"
for sd in 10041 10051 10061 10071; do
  tag=g74_nh_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night73 no-handoff vs production, 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night73 done" >> $R
