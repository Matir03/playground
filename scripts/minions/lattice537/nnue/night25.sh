#!/bin/bash
# Cheap scaling, exploration (2026-11-02): tier-1 PUCT prior = softmax(child value / tau1) with tau1 1.0 is ~uniform
# over ~450 root kids, and U = c1 p sqrt(N)/(1+n) grows with sqrt(N): at 4000 visits it spreads visits away from the
# best turns (picked child visits 262 at 2000 vs 268 at 4000). Arms at 4000 (bpp binary, 3 seeds, paired vs max
# control g25_max): c1 0.75; tau1 0.1 (sharper value prior).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.bpp
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night24.sh > /dev/null; do sleep 30; done
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for arm in "c075|1.0|,c1=0.75" "t01|0.1|"; do
  IFS='|' read -r name tau extra <<< "$arm"
  for sd in 9601 10011 10021; do
    tag=g28_${name}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=$tau,lite=2,fpu=0,ws=1,wq=1,lz=1$extra@$O/m6e/n8.bin:$G" \
      --b "$Q" --n1 4000 --n1-b 800 --pairs 32 --threads 24 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night25 $name seed $sd (m6e 4000 vs prod 800): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs max: $(pd g25_max_$sd $tag)" >> $R
  done
done
echo "$(date +%H:%M) night25 done" >> $R
