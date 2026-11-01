#!/bin/bash
# Pick rule for the energy tier 1 (2026-10-31 19:35): esgrid showed et at -0.05..-0.07 vs the old tier 1 -0.027 whether
# wide or deep; same searches with pk=1 (best mean, >= 2 visits) and pk=2 (lower bound mean - 0.1/sqrt(n)).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for v in "fr10_2000_pk1|lite=2,ws=1,et=1,fr=0.1,pk=1|2000|16" "fr10_2000_pk2|lite=2,ws=1,et=1,fr=0.1,pk=2|2000|16" \
         "raw2000_pk1|lite=2,ws=1,et=1,pk=1|2000|16" "raw2000_pk2|lite=2,ws=1,et=1,pk=2|2000|16"; do
  IFS='|' read -r name opts n1 inf <<< "$v"
  out=$O/tc_es_$name.jsonl
  [ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "pw=16/0.5:cheap=1.0,$opts@$O/m5e/n8.bin:$G" --b "$Q" \
    --reference "$Q" --n1-a $n1 --n1-b 800 --n1-ref 3200 --inflight-a $inf --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) pkgrid $name ($opts, n1 $n1, inflight $inf): $(python3 $S/nnue/tc.py $out)" >> $R
done
echo "$(date +%H:%M) pkgrid done" >> $R
