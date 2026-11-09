#!/bin/bash
# vb158 (2026-11-09): replicate vb154's match (value-batched-data net vs plain-data net: 0.531 +- 0.044, seed 6401) on a second seed
# before the cycle relies on it. 128 games, 800 visits, same search.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/vb154; S=scripts/minions/lattice537; R=$D/nnue8/results.txt; BIN=$D/nnue8/minions-engine.strunk
QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100"
[ -f $O/match2.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$QP:$O/net_on_eq" --b "$QP:$O/net_off" \
  --pairs 64 --n1 800 --threads 32 --seed 7707 --openings $D/openings_even256.bin --even-bid --game-log $O/match2.jsonl > $O/match2.log 2>&1 && touch $O/match2.done; }
echo "$(date +%H:%M) vb158 match net_on_eq vs net_off seed 7707 (800, 128 games): $(grep '^A score' $O/match2.log || tail -2 $O/match2.log)" >> $R
