#!/bin/bash
# Verification for the energy tier 1 (2026-10-31 22:15): games8 lost 0.203 (2000) / 0.188 (equal time) picking the 1-ply
# max over ~1300 root turns (its own picked values 0.46 vs the old tier 1's 0.375: winner's curse). sh=f: the last f of
# the visits go to the top k by 1-ply value in sequential halving rounds, pick = best mean. Turn comparison on lost_pos
# (2000 visits), then 32 pairs of games for the best vs gen1365 production 800 (old tier 1 at 2000: 0.312).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
V="sh25k8|lite=2,ws=1,et=1,sh=0.25,shk=8 sh50k8|lite=2,ws=1,et=1,sh=0.5,shk=8 sh25k16|lite=2,ws=1,et=1,sh=0.25,shk=16 sh50k4|lite=2,ws=1,et=1,sh=0.5,shk=4"
for v in $V; do
  IFS='|' read -r name opts <<< "$v"
  out=$O/tc_sh_$name.jsonl
  [ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "pw=16/0.5:cheap=1.0,$opts@$O/m5e/n8.bin:$G" --b "$Q" \
    --reference "$Q" --n1-a 2000 --n1-b 800 --n1-ref 3200 --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) shgrid $name ($opts, n1 2000): $(python3 $S/nnue/tc.py $out)" >> $R
done
best=$(for v in $V; do IFS='|' read -r name opts <<< "$v"; [ -s $O/tc_sh_$name.jsonl ] && echo "$($PY -c "
import json,sys,statistics as st
r=[json.loads(l) for l in open('$O/tc_sh_$name.jsonl')]
print(st.mean(x['va']-x['vb'] for x in r if x['va'] is not None and x['vb'] is not None))") $name|$opts"; done | sort -gr | head -1 | cut -d' ' -f2)
IFS='|' read -r bname bopts <<< "$best"
echo "$(date +%H:%M) shgrid best: $bname" >> $R
if [ ! -f $O/g9_$bname.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,$bopts@$O/m5e/n8.bin:$G" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 \
    --threads 32 --seed 9501 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g9_$bname.jsonl > $O/g9_$bname.log 2>&1 \
    && touch $O/g9_$bname.done
fi
echo "$(date +%H:%M) shgrid games $bname (A 2000 vs B 800): $(grep '^A score' $O/g9_$bname.log || tail -1 $O/g9_$bname.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/g9_$bname.jsonl | tr '\n' ' ')" >> $R
echo "$(date +%H:%M) shgrid done" >> $R
