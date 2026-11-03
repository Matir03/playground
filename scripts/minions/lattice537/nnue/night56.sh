#!/bin/bash
# Where does p=16 help: root or below? (2026-11-03: p=16 vs max h2h 800 ~0.44, 1600 0.531, 3200 0.604, 6400 0.672.)
# t1x dbp = exponent below the root. Arms vs max h2h: root max + below p16 (bp=inf+dbp=16), root p16 + below max
# (bp=16+dbp=inf); at 800 and 3200, 3 seeds.
cd /home/matir/playground
while pgrep -x night55.sh > /dev/null || pgrep -x night54.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for arm in "rootmax_deep16:bp=inf+dbp=16" "root16_deepmax:bp=16+dbp=inf"; do
  name=${arm%%:*}; x=${arm#*:}
  P="pw=16/0.5:quickp:t1x=$x+rp=0.5+rl=2:vprior=100:$G"
  for nv in 800 3200; do
    for sd in 9601 10011 10021; do
      tag=g59_${name}_${nv}_$sd
      [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$Q" --n1 $nv --pairs 32 --threads 32 --seed $sd \
        --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
      echo "$(date +%H:%M) night56 $name vs max head-to-head at $nv seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
    done
  done
done
echo "$(date +%H:%M) night56 done" >> $R
