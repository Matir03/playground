#!/bin/bash
# Where does the cheap player stop scaling? (2026-11-02) 2000 -> 4000 loses (-0.083). m6e at 1000 visits on the 3 table
# seeds (bpp binary, max backup; paired vs the 4000 control g25_max and listed beside m6e 2000 on .slot).
# Diagnostic so far (game-log medians, 2000 vs 4000): root kids 453 vs 453 (root stops widening), picked child visits
# 262 vs 268 (extra visits do not go to the pick), t1 nodes 3536 vs 7417.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.bpp
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night23.sh > /dev/null; do sleep 30; done
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for sd in 9601 10011 10021; do
  tag=g27_n1000_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m6e/n8.bin:$G" \
    --b "$Q" --n1 1000 --n1-b 800 --pairs 32 --threads 32 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night24 m6e 1000 visits seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs 4000 (bpp max): $(pd g25_max_$sd $tag)" >> $R
done
echo "$(date +%H:%M) night24 done" >> $R
