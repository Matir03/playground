#!/bin/bash
# Quick eval (2026-10-24): did max-backup self-play data move the nets? Gate settings (max backup) both seats.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/maxeval
mkdir -p $O
P=pw=16/0.5:t1x=bp=inf:vprior=100:
m() {  # m <name> <a gen> <b gen> <seed>
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a $P$D/nets/gen$2 --b $P$D/nets/gen$3 --pairs 32 \
    --n1 800 --threads 32 --seed $4 --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  echo "$1 (gen$2 vs gen$3): $(grep '^A score' $O/$1.log)" >> $O/results.txt
}
m g1365_v_g1363 1365 1363 1101
m g1364_v_g1363 1364 1363 1102
m g1365_v_g1356 1365 1356 1103
echo done >> $O/results.txt
