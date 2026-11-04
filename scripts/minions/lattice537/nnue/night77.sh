#!/bin/bash
# night77: dp + no hand-off together (t1x dp=1+nh=1, arena build) vs production (dp=0 nh=0), 800 visits each; 4 seeds x 64. (dp alone 0.492 +- 0.022 over 512; nh alone 0.514 +- 0.031 over 256.)
cd /home/matir/playground
while pgrep -x tput58.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.arena
R=$O/results.txt
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+nh=1:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=0+nh=0:vprior=100:$G"
for sd in 10161 10171 10181 10191; do
  tag=g77_dpnh_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night77 dp+nh vs production, 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night77 done" >> $R
