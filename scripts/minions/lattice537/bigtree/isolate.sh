#!/bin/bash
# Why did V lose 0.219 (twice)? After redo2: (a) V searched with its (untrained) prior head instead of kid-value
# priors (t2vprior=0:), (b) gen1365 itself with kid-value priors at tau 0.1 (the exported setting) vs gen1365.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/bigtree/train2; P=$D/nets/gen1365
while pgrep -x redo2.sh > /dev/null; do sleep 20; done
SP=pw=16/0.5:t1x=bp=inf:vprior=100:
m() {  # m <name> <A spec> <seed>
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a "$2" --b $SP$P --pairs 32 \
    --n1 800 --threads 32 --seed $3 --opening-turns 2 --even-bid --game-log $O/m_$1.jsonl > $O/m_$1.log 2>&1
  echo "$1 vs gen1365: $(grep '^A score' $O/m_$1.log)" >> $O/results.txt
}
m V_priorhead "t2vprior=0:$SP$O/V" 3501
m g1365_tau01 "t2vprior=0.1:$SP$P" 3502
echo done2 >> $O/results.txt
