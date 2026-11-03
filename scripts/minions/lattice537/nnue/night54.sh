#!/bin/bash
# p=16 as a single production setting? (2026-11-03: h2h vs max at 1600 0.531 over 3 seeds; p=8 was 0.474.) Needs to hold
# at production's 800 too: p=16 vs max h2h at 800 on 5 seeds, and 1600 on seeds 10031/10041 (-> 5 seeds at 1600).
cd /home/matir/playground
while pgrep -x night53.sh > /dev/null || pgrep -x night52.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.5+rl=2:vprior=100:$G"
run() { nv=$1; sd=$2; tag=g57_h2h_bp16_${nv}_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$Q" --n1 $nv --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night54 bp=16 vs max head-to-head at $nv seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R; }
for sd in 9601 10011 10021 10031 10041; do run 800 $sd; done
for sd in 10031 10041; do run 1600 $sd; done
echo "$(date +%H:%M) night54 done" >> $R
