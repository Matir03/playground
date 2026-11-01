#!/bin/bash
# NNUE-focused overnight queue (2026-11-01 00:30, user: diverse, NNUE work), after night4.sh. Training variants on the
# energy rows (rows_energy{,2,3}.bin; split-pos holdout), each then scored by turn-compare on lost_pos (seed-rule walk,
# 800 visits, vs prod 800, ref 3200; m5e baseline -0.027 at 800 with fb2). Variants: L1 2048 / 512, energy weight 2.0 /
# 0.5, listwise sibling rank loss (variants train on m6e's 3 files; baselines m5e/m6e scored first, same config), 5 epochs, + slot rows (rows_slot*.bin) as extra energy data.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
E="$O/rows_energy.bin $O/rows_energy2.bin $O/rows_energy3.bin"
while pgrep -x night4.sh > /dev/null; do sleep 60; done
for v in "m5e|baseline (already trained)|-" "m6e|baseline (already trained)|-" "v_l2k|--l1 2048 --epochs 3 --energy 1.0|$E" "v_l512|--l1 512 --epochs 3 --energy 1.0|$E" "v_e2|--l1 1024 --epochs 3 --energy 2.0|$E" \
         "v_e05|--l1 1024 --epochs 3 --energy 0.5|$E" "v_rank|--l1 1024 --epochs 3 --energy 1.0 --rank 1.0|$E" \
         "v_ep5|--l1 1024 --epochs 5 --energy 1.0|$E" "v_slot|--l1 1024 --epochs 3 --energy 1.0|$E $O/rows_slot.bin $O/rows_slot2.bin"; do
  IFS='|' read -r name flags rows <<< "$v"
  if [ ! -f $O/$name/n8.bin ]; then
    $PY $S/nnue/n8train.py --rows $rows --out $O/$name --batch 8192 --lr 2e-3 --threads 8 --split-pos $flags > $O/$name.log 2>&1
  fi
  echo "$(date +%H:%M) night5 train $name: $(grep '^step' $O/$name.log | tail -1 | cut -d'|' -f2-6)" >> $R
  out=$O/tc_n5_$name.jsonl
  [ -f $O/$name/n8.bin ] && { [ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/$name/n8.bin:$G" \
    --b "$Q" --reference "$Q" --n1-a 800 --n1-b 800 --n1-ref 3200 --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out; }
  echo "$(date +%H:%M) night5 tc $name: $(python3 $S/nnue/tc.py $out 2>&1 | cut -c1-160)" >> $R
done
echo "$(date +%H:%M) night5 done" >> $R
