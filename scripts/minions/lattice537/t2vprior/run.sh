#!/bin/bash
# Step 1 of the large-tree plan (2026-10-24): can tier-2 priors come from the kid values (t2vprior=<tau>:, logits =
# values / tau) instead of the learned prior head? Champion 1356 both seats, gate settings (max backup).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2vprior
mkdir -p $O
while ! grep -q "^done" $D/maxeval/results.txt 2>/dev/null; do sleep 20; done
P=pw=16/0.5:t1x=bp=inf:vprior=100:$D/nets/gen1356
m() {  # m <name> <A prefix> <seed>
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a "$2$P" --b "$P" --pairs 32 \
    --n1 800 --threads 32 --seed $3 --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  echo "$1 ($2 vs learned priors): $(grep '^A score' $O/$1.log)" >> $O/results.txt
}
m tau005 t2vprior=0.05: 2201
m tau015 t2vprior=0.15: 2202
m uniform t2temp=inf: 2203
echo done >> $O/results.txt
