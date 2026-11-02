#!/bin/bash
# Disentangle m8e's drop (seed 9601: -0.13 vs m6e/m7e): windowed shuffle vs the new data. m7w = m7e's exact recipe
# on the same 4 files but --window 16 --window-mix 4 (as m8e). Games at seeds 9601 and 10011, paired vs m7e there.
# If m7w ~ m7e: the energy5 data hurts (match positions, 2x denser); if m7w ~ m8e: the windowed shuffle hurts.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night15.sh > /dev/null || pgrep -x night16.sh > /dev/null; do sleep 60; done
E="$O/rows_energy.bin $O/rows_energy2.bin $O/rows_energy3.bin $O/rows_energy4.bin"
[ -f $O/m7w/n8.bin ] || $PY $S/nnue/n8train.py --rows $E --out $O/m7w --l1 1024 --epochs 3 --batch 8192 --lr 2e-3 --threads 8 --split-pos --energy 1.0 --window 16 --window-mix 4 > $O/m7w.log 2>&1
echo "$(date +%H:%M) night17 train m7w (m7e + windowed shuffle): $(grep '^step' $O/m7w.log | tail -1 | cut -d'|' -f2-6)" >> $R
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*'; }
for v in "g22_m7w|9601|g20_m7e" "g22_m7w_s2|10011|g20_m7e_s2"; do
  IFS='|' read -r tag sd ref <<< "$v"
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m7w/n8.bin:$G" \
    --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night17 m7w seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs m7e $(pd $ref $tag)" >> $R
done
echo "$(date +%H:%M) night17 done" >> $R
