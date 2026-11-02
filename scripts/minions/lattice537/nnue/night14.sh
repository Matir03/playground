#!/bin/bash
# m7e (2026-11-01 evening): m6e's recipe (energy 1.0, l1 1024, 3 epochs) on all 4 energy files (+ rows_energy4,
# 5000 new positions) -- data is the lever (m6e on 3 files +0.078 +- 0.060 vs m5e on 2). n8train now keeps rows
# memory-mapped (anon 18 -> 6 GB on 3 files). Turn-compare on the 120 lost positions (m6e -0.021), then games at
# 2000 vs prod 800 on seed 9601, paired with m5e (0.328) and m6e (0.406).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x satcap7.sh > /dev/null || pgrep -x satcap6.sh > /dev/null || pgrep -x satcap5.sh > /dev/null || pgrep -x satcap4.sh > /dev/null || pgrep -x satcap3.sh > /dev/null || pgrep -x night13.sh > /dev/null; do sleep 60; done
E="$O/rows_energy.bin $O/rows_energy2.bin $O/rows_energy3.bin $O/rows_energy4.bin"
[ -f $O/m7e/n8.bin ] || $PY $S/nnue/n8train.py --rows $E --out $O/m7e --l1 1024 --epochs 3 --batch 8192 --lr 2e-3 --threads 8 --split-pos --energy 1.0 > $O/m7e.log 2>&1
echo "$(date +%H:%M) night14 train m7e (4 energy files): $(grep '^step' $O/m7e.log | tail -1 | cut -d'|' -f2-6)" >> $R
out=$O/tc_n5_m7e.jsonl
[ -f $O/m7e/n8.bin ] && { [ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m7e/n8.bin:$G" \
  --b "$Q" --reference "$Q" --n1-a 800 --n1-b 800 --n1-ref 3200 --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out; }
echo "$(date +%H:%M) night14 tc m7e: $(python3 $S/nnue/tc.py $out 2>&1 | cut -c1-160)" >> $R
[ -f $O/g20_m7e.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m7e/n8.bin:$G" \
  --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 9601 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/g20_m7e.jsonl > $O/g20_m7e.log 2>&1 && touch $O/g20_m7e.done; }
echo "$(date +%H:%M) night14 games m7e (A 2000 vs B 800, seed 9601): $(grep '^A score' $O/g20_m7e.log || tail -1 $O/g20_m7e.log) | paired vs m5e: $(python3 $S/nnue/paired.py $O/rc_slot.jsonl $O/g20_m7e.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*') | vs m6e: $(python3 $S/nnue/paired.py $O/g13_m6e.jsonl $O/g20_m7e.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*')" >> $R
echo "$(date +%H:%M) night14 done" >> $R
