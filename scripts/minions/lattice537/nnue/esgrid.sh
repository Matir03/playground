#!/bin/bash
# Energy tier 1 with the SEED rule (user 2026-10-31: walk Q = max over live options, an unvisited option = the parent's seed, i.e. its initial value; exhausted ones out). Does it improve with visits? Turn comparison on
# the 120 lost-game positions (lost_pos.bin) vs production 800 (B reused), reference 3200; baseline m5e: 800 -0.027,
# 2000 -0.024. raw800 (the rule as stated) gave -0.057 at depth 1.00 (2026-10-31 18:33); variants: FPU reduction fr=d
# (unvisited = seed - d) at 800/2000/5000 visits.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for v in "raw800|lite=2,ws=1,et=1|800|16" "fr05_800|lite=2,ws=1,et=1,fr=0.05|800|16" "fr10_800|lite=2,ws=1,et=1,fr=0.1|800|16" \
         "fr20_800|lite=2,ws=1,et=1,fr=0.2|800|16" "raw2000|lite=2,ws=1,et=1|2000|16" "fr10_2000|lite=2,ws=1,et=1,fr=0.1|2000|16" \
         "fr20_2000|lite=2,ws=1,et=1,fr=0.2|2000|16" "fr10_5000f64|lite=2,ws=1,et=1,fr=0.1|5000|64"; do
  IFS='|' read -r name opts n1 inf <<< "$v"
  out=$O/tc_es_$name.jsonl
  [ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "pw=16/0.5:cheap=1.0,$opts@$O/m5e/n8.bin:$G" --b "$Q" \
    --reference "$Q" --n1-a $n1 --n1-b 800 --n1-ref 3200 --inflight-a $inf --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) esgrid $name ($opts, n1 $n1, inflight $inf): $(python3 $S/nnue/tc.py $out)" >> $R
done
echo "$(date +%H:%M) esgrid done" >> $R
