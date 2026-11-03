#!/bin/bash
# Power-mean tier-1 backup across visit counts (2026-11-02): at 3200, bp=8 scored 0.641 vs max 0.570 on seed 9601. Does
# it help at 800 and 1600 too? Prod bp=8 at 800 vs prod max at 800; prod bp=8 at 1600 vs prod max at 800 (compare with
# max at 1600: 0.570 over 5 seeds). 3 seeds.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
P8="pw=16/0.5:quickp:t1x=bp=8+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night46.sh > /dev/null; do sleep 30; done
for nv in 800 1600; do
  for sd in 9601 10011 10021; do
    tag=g50_bp8_${nv}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$P8" --b "$Q" --n1 $nv --n1-b 800 --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night47 prod $nv bp=8 vs prod 800 max seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
  done
done
echo "$(date +%H:%M) night47 done" >> $R
