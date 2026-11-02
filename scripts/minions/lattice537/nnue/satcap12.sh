#!/bin/bash
# wod at EQUAL TIME (2026-11-02): wod at 2000 visits ran 2.29 s/turn vs per-child m5e ~4.7 (rc_slot) and scored
# -0.117 +- 0.049 paired -- half the time. wod at 4000 visits (~equal time), seed 9601, paired vs rc_slot (0.328).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.wod; R=$O/results.txt
PY=python/.venv/bin/python
while pgrep -x satcap11.sh > /dev/null || pgrep -x satcap10.sh > /dev/null; do sleep 30; done
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,wod=1"
[ -f $O/wod_s16_4k.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G" --b "$Q" --n1 4000 --n1-b 800 \
  --pairs 32 --threads 24 --seed 9601 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/wod_s16_4k.jsonl > $O/wod_s16_4k.log 2>&1 && touch $O/wod_s16_4k.done; }
echo "$(date +%H:%M) satcap12 wod at 4000 visits (equal time to per-child 2000; seed 9601): $(grep '^A score' $O/wod_s16_4k.log || tail -1 $O/wod_s16_4k.log) | paired vs per-child 2000 no-wod: $(python3 $S/nnue/paired.py $O/rc_slot.jsonl $O/wod_s16_4k.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*') | s/turn: $($PY $S/nnue/secs_per_visit.py $O/wod_s16_4k.jsonl | tr '\n' ' ')" >> $R
echo "$(date +%H:%M) satcap12 done" >> $R
