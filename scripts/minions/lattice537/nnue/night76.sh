#!/bin/bash
# night76: night76 replicated on 4 new seeds (night76: 0.469/0.484/0.484/0.477 = 0.479 +- 0.031, all below 0.5). exact DP realizer (t1x dp=1: complete declarations decided by dp_decide, exact and ~2 us) vs production (dp=0), 800 visits each = the legality effect alone (more witnesses); 4 seeds x 64.
cd /home/matir/playground
while pgrep -x tput56.sh > /dev/null || pgrep -x prof56.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.dp2
R=$O/results.txt
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=0:vprior=100:$G"
for sd in 10121 10131 10141 10151; do
  tag=g74_dp_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night76 dp vs production, 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night76 done" >> $R
