#!/bin/bash
# After n8energy2.sh (m5e): turn comparisons with the current best config (spawn walk + feedback + necro check) for m4e,
# m4te, m5e; then 32 equal-time pairs vs gen1365 production (A 2000 visits) for the best by turn comparison.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
OPTS="1.0,lite=2,fpu=0,ws=1,fb=2"
while pgrep -x n8energy2.sh > /dev/null || pgrep -x games2.sh > /dev/null; do sleep 30; done
for m in m4e m4te m5e; do
  out=$O/tc_e4_$m.jsonl
  [ -f $O/$m/n8.bin ] || continue
  [ -s $out ] || $BIN turn-compare --positions $D/deep/positions.bin --count 60 --a "pw=16/0.5:cheap=$OPTS@$O/$m/n8.bin:$G" --b "$Q" --reference "$Q" \
    --n1-a 800 --n1-b 800 --n1-ref 3200 --threads 8 --b-from $O/tc_base.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) eval3 $m turn-compare ($OPTS): $(python3 $S/nnue/tc.py $out)" >> $R
done
best=$(for m in m4e m4te m5e; do [ -s $O/tc_e4_$m.jsonl ] && echo "$($PY - $O/tc_e4_$m.jsonl <<'PY'
import json, sys, statistics as st
r = [json.loads(l) for l in open(sys.argv[1])]
print(st.mean(x["va"] - x["vb"] for x in r if x["va"] is not None and x["vb"] is not None))
PY
) $m"; done | sort -gr | head -1 | awk '{print $2}')
echo "$(date +%H:%M) eval3 best: $best" >> $R
A="pw=16/0.5:cheap=$OPTS@$O/$best/n8.bin:$G"
if [ ! -f $O/g3_et.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 8301 \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g3_et.jsonl > $O/g3_et.log 2>&1 && touch $O/g3_et.done
fi
echo "$(date +%H:%M) eval3 games $best (A 2000 visits vs B 800): $(grep '^A score' $O/g3_et.log || tail -1 $O/g3_et.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/g3_et.jsonl | tr '\n' ' ')" >> $R
echo "$(date +%H:%M) eval3 done" >> $R
