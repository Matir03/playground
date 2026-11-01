#!/bin/bash
# Per-node slot head vs per-child NNUE on the same data (rows_slot + rows_slot2, 2026-11-01; holdout = positions
# id % 33 == 0 in both): s1 (slot head, l1 1024, hid 32), s2 (hid 64), control c_slot (n8train --energy 1.0
# --split-pos, per-child forwards). Compare energy KL / top-1, value corr / mae, sibling regret; the slot head also
# reports its sd calibration (+-1 / +-2 sd coverage). s3 = slot head on m5e's frozen transformer (walk-ready), then
# scored in the walk (turn-compare + games).
cd /home/matir/playground
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x t1sweep.sh > /dev/null || pgrep -x night6.sh > /dev/null || pgrep -x night3.sh > /dev/null; do sleep 60; done
F="$O/rows_slot.bin $O/rows_slot2.bin"
for v in "s3|--hid 32 --ft-from $O/m5e/n8.pt" "s1|--hid 32" "s2|--hid 64"; do
  IFS='|' read -r name flags <<< "$v"
  [ -f $O/$name/slot.pt ] || $PY $S/nnue/slottrain.py --data $F --out $O/$name --epochs 3 --batch 2048 --lr 2e-3 --threads 8 $flags > $O/$name.log 2>&1
  echo "$(date +%H:%M) night7 slot head $name ($flags): $(grep '^step' $O/$name.log | tail -1 | cut -d'|' -f2-)" >> $R
done
[ -f $O/c_slot/n8.bin ] || $PY $S/nnue/n8train.py --rows $F --out $O/c_slot --l1 1024 --epochs 3 --batch 8192 --lr 2e-3 --threads 8 --split-pos \
  --energy 1.0 > $O/c_slot.log 2>&1
echo "$(date +%H:%M) night7 per-child control c_slot: $(grep '^step' $O/c_slot.log | tail -1 | cut -d'|' -f2-7)" >> $R
# s3 (slot head on m5e's frozen transformer) in the walk: turn-compare on lost_pos and 32 pairs vs production 800
source scripts/ort-env.sh > /dev/null 2>&1
G=$D/nets/gen1365; BIN=$O/minions-engine.slot
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
if [ -f $O/s3/slot.bin ]; then
  A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,slot=$O/s3/slot.bin@$O/m5e/n8.bin:$G"
  out=$O/tc_n7_s3.jsonl
  [ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "$A" --b "$Q" --reference "$Q" --n1-a 800 --n1-b 800 --n1-ref 3200 \
    --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) night7 tc slot walk s3 (n1 800): $(python3 $S/nnue/tc.py $out 2>&1 | cut -c1-200)" >> $R
  [ -f $O/g15_s3.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 9931 \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g15_s3.jsonl > $O/g15_s3.log 2>&1 && touch $O/g15_s3.done; }
  echo "$(date +%H:%M) night7 games slot walk s3 (A 2000 vs B 800; per-child seed-rule walk 0.328): $(grep '^A score' $O/g15_s3.log || tail -1 $O/g15_s3.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/g15_s3.jsonl | tr '\n' ' ')" >> $R
  # NNUE-CDF screening (user: save GPU visits with the NNUE's distribution): scr 0.05 / 0.15, same walk and visits
  # slv: option values and seeds from the slot head too (21 vs 44 evals/turn in the walk bench)
  Av="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,slot=$O/s3/slot.bin,slv=1@$O/m5e/n8.bin:$G"
  [ -f $O/g15_s3slv.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$Av" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 9951 \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g15_s3slv.jsonl > $O/g15_s3slv.log 2>&1 && touch $O/g15_s3slv.done; }
  echo "$(date +%H:%M) night7 games slot walk s3 + slv (A 2000 vs B 800): $(grep '^A score' $O/g15_s3slv.log || tail -1 $O/g15_s3slv.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/g15_s3slv.jsonl | tr '\n' ' ')" >> $R
  for scr in 0.05 0.15; do
    As="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,slot=$O/s3/slot.bin,scr=$scr@$O/m5e/n8.bin:$G"
    [ -f $O/g15_s3scr$scr.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$As" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 \
      --seed 9941 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g15_s3scr$scr.jsonl > $O/g15_s3scr$scr.log 2>&1 \
      && touch $O/g15_s3scr$scr.done; }
    sh=$(python3 -c "
import json
g=s=n=0
for l in open('$O/g15_s3scr$scr.jsonl'):
    for t in json.loads(l)['turns']:
        se=t.get('search') or {}
        if t.get('mover')=='a' and 'screened' in se: s+=se['screened']; g+=se.get('gpu_calls',0); n+=1
print(f'screened {s/max(n,1):.0f}/turn, gpu calls {g/max(n,1):.0f}/turn over {n} turns')" 2>&1 | tail -1)
    echo "$(date +%H:%M) night7 games slot walk s3 + screening scr=$scr (A 2000 vs B 800): $(grep '^A score' $O/g15_s3scr$scr.log || tail -1 $O/g15_s3scr$scr.log) | $sh | s/turn: $($PY $S/nnue/secs_per_visit.py $O/g15_s3scr$scr.jsonl | tr '\n' ' ')" >> $R
  done
fi
echo "$(date +%H:%M) night7 done" >> $R
