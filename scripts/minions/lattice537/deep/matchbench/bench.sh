#!/bin/bash
# Match throughput: bench.sh <name> <threads> <pairs> [env...]; turns searched per wall second.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; B=$D/deep/matchbench
name=$1 th=$2 pairs=$3; shift 3
S=pw=16/0.5:t1x=bp=inf:vprior=100:$D/nets/gen1362
t0=$(date +%s.%N)
env "$@" ${BIN:-./target/release/minions-engine} steps-match --a $S --b $S --pairs $pairs --n1 800 --threads $th --seed 777 --opening-turns 2 --even-bid $EXTRA \
  --game-log $B/$name.jsonl > $B/$name.log 2>&1
t1=$(date +%s.%N)
turns=$(python3 -c "import json; print(sum(sum(1 for t in json.loads(l)['turns'] if t.get('search') and 'cands' in t['search']) for l in open('$B/$name.jsonl')))")
echo "$name threads $th pairs $pairs env [$*]: $(python3 -c "print(f'{$t1-$t0:.0f} s, $turns turns, {$turns/($t1-$t0):.2f} turns/s')")" >> $B/results.txt
