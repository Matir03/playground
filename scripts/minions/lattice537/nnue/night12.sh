#!/bin/bash
# Games for night5's best training variants (2026-11-01): the two variants with the best turn-compare A-B (v_* only;
# v_e2 +0.001 vs m6e -0.021 so far), 32 pairs at 2000 vs prod 800 on seed 9601 -- paired with m5e 0.328 and m6e 0.406
# there (paired.py rc_slot.jsonl / g13_m6e.jsonl).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x night5b.sh > /dev/null || pgrep -x night11.sh > /dev/null || pgrep -x night10.sh > /dev/null || pgrep -x night8.sh > /dev/null || pgrep -x night5.sh > /dev/null; do sleep 60; done
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
best=$(grep "night5 tc v_" $R | sed 's/.*night5 tc \(v_[a-z0-9]*\):.*A-B \([-+0-9.]*\) .*/\2 \1/' | sort -gr | head -2 | cut -d' ' -f2)
echo "$(date +%H:%M) night12 games for: $(echo $best)" >> $R
for name in $best; do
  [ -f $O/$name/n8.bin ] || continue
  [ -f $O/g19_$name.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/$name/n8.bin:$G" \
    --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 9601 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/g19_$name.jsonl > $O/g19_$name.log 2>&1 && touch $O/g19_$name.done; }
  echo "$(date +%H:%M) night12 games $name (A 2000 vs B 800, seed 9601): $(grep '^A score' $O/g19_$name.log || tail -1 $O/g19_$name.log) | paired vs m5e / m6e: $(python3 $S/nnue/paired.py $O/rc_slot.jsonl $O/g19_$name.jsonl | cut -d: -f2 | cut -c1-80) / $(python3 $S/nnue/paired.py $O/g13_m6e.jsonl $O/g19_$name.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*')" >> $R
done
echo "$(date +%H:%M) night12 done" >> $R
