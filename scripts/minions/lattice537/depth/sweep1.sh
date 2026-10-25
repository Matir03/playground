#!/bin/bash
# Depth-split tier-1 search (user, 2026-10-24 night): very wide at the root's own turns, narrower (and so deeper)
# below, values below a mix. Same net (gen1365) both seats, 800 visits, 64 games each vs the production search
# (pw16/0.5, max backup everywhere). t1x keys: dc/da = widening below the root, dbp = backup p below the root
# (0 = mean). Binary: target-ts2 (has the keys).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/depth/sweep1; P=$D/nets/gen1365
mkdir -p $O
BIN=./target-ts2/release/minions-engine
BASE=pw=16/0.5:t1x=bp=inf:vprior=100:$P
m() {  # m <name> <A spec> <seed>
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$2$P" --b $BASE --pairs 32 \
    --n1 800 --threads 32 --seed $3 --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  echo "$1 ($2): $(grep '^A score' $O/$1.log)" >> $O/results.txt; touch $O/$1.done
}
m r16_d4      pw=16/0.5:t1x=bp=inf,dc=4:vprior=100:        4101
m r32_d4      pw=32/0.5:t1x=bp=inf,dc=4:vprior=100:        4102
m r32_d8      pw=32/0.5:t1x=bp=inf,dc=8:vprior=100:        4103
m r16_dmean   pw=16/0.5:t1x=bp=inf,dbp=0:vprior=100:       4104
m r16_d4mean  pw=16/0.5:t1x=bp=inf,dc=4,dbp=0:vprior=100:  4105
m r16_d4p16   pw=16/0.5:t1x=bp=inf,dc=4,dbp=16:vprior=100: 4106
m r32_all     pw=32/0.5:t1x=bp=inf:vprior=100:             4107
echo done >> $O/results.txt
