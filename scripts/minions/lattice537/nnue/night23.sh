#!/bin/bash
# Cheap scaling, next suspect (2026-11-02): the power-mean backup did not fix 2000->4000 (p4 ~ max). Widening grows
# as pw_c * n^alpha, so at 4000 visits interior nodes hold many NNUE-ranked children whose selection follows NNUE
# errors. Arms at 4000 (m6e vs prod 800, bpp binary, 3 seeds, paired vs the max control g25_max): slower widening
# alpha 0.4 everywhere; interior widening capped lower (pwi=8, root keeps 16/0.5).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.bpp
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night22.sh > /dev/null; do sleep 30; done
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for arm in "a04|pw=16/0.4|" "pwi8|pw=16/0.5|,pwi=8"; do
  IFS='|' read -r name pw extra <<< "$arm"
  for sd in 9601 10011 10021; do
    tag=g26_${name}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$pw:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1$extra@$O/m6e/n8.bin:$G" \
      --b "$Q" --n1 4000 --n1-b 800 --pairs 32 --threads 24 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night23 $name seed $sd (m6e 4000 vs prod 800): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs max: $(pd g25_max_$sd $tag)" >> $R
  done
done
echo "$(date +%H:%M) night23 done" >> $R
