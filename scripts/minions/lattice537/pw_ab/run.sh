#!/bin/bash
# Tier-1 widening schedule k(N) = ceil(c * N^alpha) at EQUAL TIME (2 s a turn,
# 16 in flight), gen 660 both sides; A = the variant, B = baseline (1, 0.5).
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
N=data/models/minions/lattice537/nets/gen660; O=data/models/minions/lattice537/pw_ab
for v in "1,0.4" "1,0.6" "0.5,0.5" "2,0.5"; do
  $O/minions-engine steps-match --a "secs=2:pw=$v:vprior=100:$N" --b "secs=2:vprior=100:$N" --pairs 64 --threads 16 --seed 790001 > "$O/pw_$v.log" 2>&1
  echo "pw $v: $(grep '^A score' "$O/pw_$v.log")" >> $O/results.txt
done
echo done >> $O/results.txt
