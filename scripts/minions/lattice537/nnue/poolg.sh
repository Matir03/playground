#!/bin/bash
# NNUE pre-filtering of GPU screens (user 2026-10-31 23:55): offline on the candidate logs, the top m by NNUE out of 4m
# generated beat production tier 2 per GPU screen (m16 0.601 vs 0.592, m64 0.635 vs 0.620); 16:1 no better. Online
# version = pool mode (k walk turns per widening into a pool, adopt its NNUE best). m5e, seed-rule walk (wq, lz), 2000
# visits: turn comparison on lost_pos for k 2/4/8, then 32 pairs of games for the best vs gen1365 production 800
# (seed-rule walk without pool: 0.328).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.cand
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x cand3.sh > /dev/null; do sleep 30; done
V="k2|1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,k=2 k4|1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,k=4 k8|1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,k=8"
for v in $V; do
  IFS='|' read -r name opts <<< "$v"
  out=$O/tc_pool_$name.jsonl
  [ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "pw=16/0.5:cheap=$opts@$O/m5e/n8.bin:$G" --b "$Q" \
    --reference "$Q" --n1-a 2000 --n1-b 800 --n1-ref 3200 --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) poolg $name ($opts, n1 2000): $(python3 $S/nnue/tc.py $out)" >> $R
done
best=$(for v in $V; do IFS='|' read -r name opts <<< "$v"; [ -s $O/tc_pool_$name.jsonl ] && echo "$($PY -c "
import json,statistics as st
r=[json.loads(l) for l in open('$O/tc_pool_$name.jsonl')]
print(st.mean(x['va']-x['vb'] for x in r if x['va'] is not None and x['vb'] is not None))") $name|$opts"; done | sort -gr | head -1 | cut -d' ' -f2)
IFS='|' read -r bname bopts <<< "$best"
echo "$(date +%H:%M) poolg best: $bname" >> $R
if [ ! -f $O/g11_$bname.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=$bopts@$O/m5e/n8.bin:$G" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 \
    --threads 32 --seed 9701 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g11_$bname.jsonl > $O/g11_$bname.log 2>&1 \
    && touch $O/g11_$bname.done
fi
echo "$(date +%H:%M) poolg games $bname (A 2000 vs B 800): $(grep '^A score' $O/g11_$bname.log || tail -1 $O/g11_$bname.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/g11_$bname.jsonl | tr '\n' ' ')" >> $R
echo "$(date +%H:%M) poolg done" >> $R
