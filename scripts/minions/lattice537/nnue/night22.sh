#!/bin/bash
# Cheap backup at 4000 visits (2026-11-02): cheap loses strength 2000 -> 4000 (-0.083, 3 seeds) while prod gains (+0.07).
# Visit-weighted power-mean backup over GPU-valued children (bpp=p) vs the max, all on the bpp binary (it has virtual
# loss; the .slot baseline g23 did not), m6e 4000 vs prod 800, 3 seeds. Arms: max (control), p=4, p=1 (mean).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.bpp
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for arm in "max|" "p4|,bpp=4" "p1|,bpp=1"; do
  IFS='|' read -r name extra <<< "$arm"
  for sd in 9601 10011 10021; do
    tag=g25_${name}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1$extra@$O/m6e/n8.bin:$G" \
      --b "$Q" --n1 4000 --n1-b 800 --pairs 32 --threads 24 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    ctl=$( [ $name != max ] && echo " | paired vs max: $(pd g25_max_$sd $tag)")
    echo "$(date +%H:%M) night22 $name seed $sd (m6e 4000 vs prod 800): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)$ctl" >> $R
  done
done
echo "$(date +%H:%M) night22 done" >> $R
