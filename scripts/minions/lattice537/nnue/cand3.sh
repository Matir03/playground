#!/bin/bash
# rp2 in the NNUE walk (2026-10-31 23:50, user: qprp2-like with the NNUE, widenings starting deeper): rp=p re-draws spawns under a Thompson-drawn good turn; best-of-k vs production tier 2 + NNUE evals per widening.
# best tier-2 widening?). Same root-only linear widening as cand.sh, on 60 deep positions with gen1356 (the net of the
# saved 32k trees), compared with production tier 2's root turns in birth order (cand_vs_t2.py).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1356; BIN=$O/minions-engine.cand
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x games10.sh > /dev/null; do sleep 30; done
for v in "fb2|1.0,lite=2,ws=1,gw=1,fb=2,sq=1" "rp50|1.0,lite=2,ws=1,gw=1,fb=2,rp=0.5,sq=1" "rp75|1.0,lite=2,ws=1,gw=1,fb=2,rp=0.75,sq=1"; do
  IFS='|' read -r name opts <<< "$v"
  out=$O/tc_cdeep3_$name.jsonl
  [ -s $out ] || $BIN turn-compare --positions $D/deep/positions.bin --count 60 --a "pw=16/1.0:cheap=$opts@$O/m5e/n8.bin:$G" --b "$Q" \
    --reference "$Q" --n1-a 128 --n1-b 16 --n1-ref 16 --threads 8 > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) cand3 $name (deep, gen1356): $($PY $S/nnue/cand_vs_t2.py $out $D/deep/run32k/trees | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) cand3 done" >> $R
