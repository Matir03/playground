#!/bin/bash
# Piece 1 of the user's simplified tier 1 (2026-10-31 22:40): candidate generation. Root-only linear widening (pw 16/1.0:
# 16 new turns per visit, each GPU-valued at its widening, gw=1; ~2000 turns over 128 visits) on the 120 lost-game
# positions; root turns logged in creation order (sq=1). Walk rules: fb2 (current: walk value = max of generated turns,
# GPU feedback), fb0 (NNUE only), wq (user: max of live children, unvisited = parent's seed, exhausted excluded).
# Curves via cand_an.py. The reference is cheap (16 visits): only the curves matter here.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.cand
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x shgrid.sh > /dev/null; do sleep 30; done
for v in "fb2|1.0,lite=2,ws=1,gw=1,fb=2,sq=1" "fb0|1.0,lite=2,ws=1,gw=1,sq=1" "wq|1.0,lite=2,ws=1,gw=1,wq=1,sq=1"; do
  IFS='|' read -r name opts <<< "$v"
  out=$O/tc_cand_$name.jsonl
  [ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "pw=16/1.0:cheap=$opts@$O/m5e/n8.bin:$G" --b "$Q" \
    --reference "$Q" --n1-a 128 --n1-b 800 --n1-ref 16 --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) cand $name: $(python3 $S/nnue/cand_an.py $out)" >> $R
done
echo "$(date +%H:%M) cand done" >> $R
