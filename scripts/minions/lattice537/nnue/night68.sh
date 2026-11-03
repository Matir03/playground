#!/bin/bash
# Tempered tier-1 path prior, more seeds (night67: lpt=8 0.531/0.547, lpt=3 0.500/0.469 vs qprp2 vprior100): lpt=8 on
# seeds 10021/10031, lpt=12 on 9601/10011/10021. 800 visits each, 64 games per seed.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.lpt
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for v in "8|10021" "8|10031" "12|9601" "12|10011" "12|10021"; do
  IFS='|' read -r T sd <<< "$v"
  A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+lpt=$T:$G"
  tag=g71_lpt${T}_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night68 qprp2 path prior lpt=$T vs qprp2 vprior100, 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) night68 done" >> $R
