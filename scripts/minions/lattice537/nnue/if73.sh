#!/bin/bash
# if73 (after tput72): is 32 tier-1 visits in flight per game weaker than 16? (tput72 F s2/if32 ~ +12% self-play turns/s.)
# A = inflight 32, B = inflight 16, both si on + dp, 800 visits, 3 seeds x 64.
cd /home/matir/playground
while pgrep -x tput72.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.si
P="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for sd in 9601 10011 10021; do
  tag=g73_if32_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$P" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 32 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) if73 inflight 32 vs 16 (si on), 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) if73 done" >> $R
