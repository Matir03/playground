#!/bin/bash
# Overnight queue part 2 (2026-11-01 00:10), after night3.sh. All vs gen1365 production 800, 32 pairs, m5e, seed-rule
# walk (wq, lz) unless noted: visit scaling 4000/6000 (does the old tier 1 + seed rule gain with visits?), widening
# along the tree (pw 8/1.0 linear, 16/0.75, 48/0.5), m6e in the same config, et sh50k4 at 3000, pool k2 at 4000.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
while pgrep -x night3.sh > /dev/null || pgrep -x night6.sh > /dev/null || pgrep -x t1sweep.sh > /dev/null || pgrep -x night7.sh > /dev/null || pgrep -x gpucap.sh > /dev/null || pgrep -x eqwide.sh > /dev/null || pgrep -x night7c.sh > /dev/null || pgrep -x night7d.sh > /dev/null || pgrep -x eqwide2.sh > /dev/null || pgrep -x seedchk.sh > /dev/null; do sleep 60; done
# 2026-11-01 08:10: n6000 / lin8 / pw16a75 / pw48 dropped (wide interior widening: 27 GB, memguard kill; eqwide2 answered
# the width question)
# 08:15: all arms on seed 9601 (paired with m5e 2000 = 0.328 there; matches are deterministic per seed)
for v in "n4000|16/0.5|$W@$O/m5e|4000" "m6e|16/0.5|$W@$O/m6e|2000" "et3000|16/0.5|1.0,lite=2,ws=1,et=1,sh=0.5,shk=4@$O/m5e|3000" \
         "pool4000|16/0.5|$W,k=2@$O/m5e|4000"; do
  IFS='|' read -r name pw opts n1 <<< "$v"
  [ -f $O/g13_$name.done ] && continue
  python3 $S/chunked_match.py $BIN steps-match --a "pw=$pw:cheap=${opts}/n8.bin:$G" --b "$Q" --n1 $n1 --n1-b 800 --pairs 32 --threads 16 \
    --seed 9601 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g13_$name.jsonl \
    > $O/g13_$name.log 2>&1 && touch $O/g13_$name.done
  echo "$(date +%H:%M) night4 $name (pw $pw, $opts, A $n1 vs B 800): $(grep '^A score' $O/g13_$name.log || tail -1 $O/g13_$name.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/g13_$name.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night4 done" >> $R
