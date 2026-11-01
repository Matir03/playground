#!/bin/bash
# User 2026-11-01: does training the trunk jointly with the NNUE improve fitting? Same data and recipe as m6e
# (rows_energy 1-3, 3 epochs, energy 1.0, split-pos holdout = unseen positions): m6e (no trunk; holdout corr 0.931,
# mae 0.0635, energy KL 0.116, top-1 0.712) vs m6te (frozen gen1356 trunk image -> accumulator bias) vs m6tj1/m6tj3
# (trunk fine-tuned jointly at 0.1x / 0.3x the lr, BN frozen). Then m6te scored by turn-compare like night5 (joint
# trunks need their own tier-1 export before the search can use them).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
E="$O/rows_energy.bin $O/rows_energy2.bin $O/rows_energy3.bin"
while pgrep -x night3.sh > /dev/null; do sleep 60; done
for v in "m6te|--trunk" "m6tj1|--joint $D/nets/gen1356/net.pt --joint-lr 0.1" "m6tj3|--joint $D/nets/gen1356/net.pt --joint-lr 0.3"; do
  IFS='|' read -r name flags <<< "$v"
  [ -f $O/$name/n8.bin ] || $PY $S/nnue/n8train.py --rows $E --out $O/$name --l1 1024 --epochs 3 --batch 8192 --lr 2e-3 --threads 8 --split-pos \
    --energy 1.0 $flags > $O/$name.log 2>&1
  echo "$(date +%H:%M) night6 $name ($flags): $(grep '^step' $O/$name.log | tail -1 | cut -d'|' -f2-7)" >> $R
done
out=$O/tc_n6_m6te.jsonl
[ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m6te/n8.bin:$G" \
  --b "$Q" --reference "$Q" --n1-a 800 --n1-b 800 --n1-ref 3200 --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out
echo "$(date +%H:%M) night6 tc m6te: $(python3 $S/nnue/tc.py $out 2>&1 | cut -c1-160)" >> $R
echo "$(date +%H:%M) night6 done" >> $R
