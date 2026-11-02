#!/bin/bash
# Same-binary visit curve (2026-11-02): the 2000 baseline (0.414) ran on .slot (no virtual loss), 1000/4000 on .bpp.
# m6e at 2000 and 3000 on .bpp (3 seeds), paired vs the 4000 control g25_max -> a clean 1000/2000/3000/4000 curve.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.bpp
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for nv in 2000 3000; do
  for sd in 9601 10011 10021; do
    tag=g29_n${nv}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m6e/n8.bin:$G" \
      --b "$Q" --n1 $nv --n1-b 800 --pairs 32 --threads 24 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night26 m6e $nv (.bpp) seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs 4000: $(pd g25_max_$sd $tag)" >> $R
  done
done
echo "$(date +%H:%M) night26 done" >> $R
