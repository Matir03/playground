#!/bin/bash
# Where the cheap player loses (2026-10-31 17:40; data and visits both plateaued at ~0.25-0.31 vs prod 800): 120 of its
# own turns from lost games (lost_pos.bin), m5e at 2000 vs production at 800, both scored by a 3200-visit reference;
# also production's candidates screened at 1 ply and m5e at 800, to split candidate quality from selection.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
C="1.0,lite=2,fpu=0,ws=1,fb=2"
run() {  # run <name> <a spec> <n1 a> [--b-from file]
  out=$O/tc_lost_$1.jsonl
  [ -s $out ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "$2" --b "$Q" --reference "$Q" \
    --n1-a $3 --n1-b 800 --n1-ref 3200 --threads 8 ${4:+--b-from $4} > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) lostdiag $1: $(python3 $S/nnue/tc.py $out)" >> $R
}
run m5e2000 "pw=16/0.5:cheap=$C@$O/m5e/n8.bin:$G" 2000
run m5e800 "pw=16/0.5:cheap=$C@$O/m5e/n8.bin:$G" 800 $O/tc_lost_m5e2000.jsonl
run prod1ply "pw=1000/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G" 800 $O/tc_lost_m5e2000.jsonl
echo "$(date +%H:%M) lostdiag done" >> $R
