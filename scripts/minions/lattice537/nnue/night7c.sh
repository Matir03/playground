#!/bin/bash
# Slot head + feature delta in play (2026-11-01): s6 (delta, hid 64, 8 epochs); then the best of s5/s6 by holdout energy
# KL in the walk: games vs production 800 at 2000 visits (per-child seed-rule walk 0.328, slot-only s3 0.125), plain and
# with screening scr 0.05.
cd /home/matir/playground
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x eqwide.sh > /dev/null || pgrep -x night7b.sh > /dev/null; do sleep 60; done
[ -f $O/s6/slot.pt ] || $PY $S/nnue/slottrain.py --data $O/rows_slot.bin $O/rows_slot2.bin --out $O/s6 --epochs 8 --batch 2048 --lr 2e-3 --threads 8 \
  --ft-from $O/m5e/n8.pt --delta --hid 64 > $O/s6.log 2>&1
echo "$(date +%H:%M) night7c slot head + delta s6 (hid 64, 8 epochs): $(grep '^step' $O/s6.log | tail -1 | cut -d'|' -f2-)" >> $R
best=$(for s in s5 s6; do [ -f $O/$s.log ] && echo "$(grep '^step' $O/$s.log | tail -1 | grep -o 'KL [0-9.]*' | cut -d' ' -f2) $s"; done | sort -g | head -1 | cut -d' ' -f2)
echo "$(date +%H:%M) night7c best delta head: $best" >> $R
source scripts/ort-env.sh > /dev/null 2>&1
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for v in "plain|" "scr05|,scr=0.05"; do
  IFS='|' read -r tag extra <<< "$v"
  A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,slot=$O/$best/slot.bin$extra@$O/m5e/n8.bin:$G"
  [ -f $O/g17_${best}_$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 \
    --seed 10011 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g17_${best}_$tag.jsonl > $O/g17_${best}_$tag.log 2>&1 \
    && touch $O/g17_${best}_$tag.done; }
  echo "$(date +%H:%M) night7c games delta slot walk $best $tag (A 2000 vs B 800; per-child 0.328, slot-only 0.125): $(grep '^A score' $O/g17_${best}_$tag.log || tail -1 $O/g17_${best}_$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/g17_${best}_$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night7c done" >> $R
