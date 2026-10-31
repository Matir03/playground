#!/bin/bash
# Depth diagnostic (2026-10-31 04:45): production's own candidates 1-ply screened (pw=1000: every visit a new root turn)
# vs production at 800 (B); and the cheap player (m4e) with tier-1 feedback into the walks (fb=1, fb=2).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy; R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
trap '$S/nnue/gen_pause.sh cont' EXIT
for v in "prod1ply|pw=1000/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G" "prod400|$Q|400" \
         "fb1|pw=16/0.5:cheap=1.0,lite=2,fpu=0,fb=1@$O/m4e/n8.bin:$G" "fb2|pw=16/0.5:cheap=1.0,lite=2,fpu=0,fb=2@$O/m4e/n8.bin:$G" \
         "fb2w|pw=16/0.5:cheap=1.0,lite=2,fpu=0,fb=2,r=4@$O/m4e/n8.bin:$G"; do
  IFS='|' read -r name spec n1 <<< "$v"; n1=${n1:-800}
  out=$O/tc_dd_$name.jsonl
  [ -s $out ] || $BIN turn-compare --positions $D/deep/positions.bin --count 60 --a "$spec" --b "$Q" --reference "$Q" \
    --n1-a $n1 --n1-b 800 --n1-ref 3200 --threads 8 --b-from $O/tc_base.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) depth-diag $name (n1 $n1): $(python3 $S/nnue/tc.py $out)" >> $R
done
echo "$(date +%H:%M) depth-diag done" >> $R
