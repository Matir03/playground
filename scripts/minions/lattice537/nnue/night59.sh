#!/bin/bash
# Swapped visit split (2026-11-03): the opposite hypothesis to night58 -- max at nodes with >= n visits, p=16 below.
# below the root. New t1x bpn=n: nodes with < n visits back up by max, the rest by p=16. bpn 32 / 128 vs max h2h at 800
# and 3200, 3 seeds. Goal: keep max's 800 result and p=16's depth gain.
cd /home/matir/playground
while pgrep -x night58.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.bpn
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for n in 32; do
  P="pw=16/0.5:quickp:t1x=bp=16+bpn=$n+bpns=1+rp=0.5+rl=2:vprior=100:$G"
  for nv in 800 3200; do
    for sd in 9601 10011 10021; do
      tag=g62_bpns${n}_${nv}_$sd
      [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$Q" --n1 $nv --pairs 32 --threads 32 --seed $sd \
        --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
      echo "$(date +%H:%M) night59 p16 swapped bpn=$n (max at >= n visits) vs max head-to-head at $nv seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
    done
  done
done
echo "$(date +%H:%M) night59 done" >> $R
