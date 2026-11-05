#!/bin/bash
# night114: WHY does wide in-flight lose under p16? Same positions, A fixed 256 vs B fixed 16 (and A fixed 64 vs B 16), both p16 3200,
# 16 pairs, with the per-search tier-1 diagnostics (t1diag.py: nodes, depth, widenings, dropped repeats, abandoned, waits, rows).
cd /home/matir/playground
while pgrep -x night113.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.diag
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for inf in 256 64; do
  tag=n114_f$inf
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow114:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$P" \
    --n1 3200 --n1-b 3200 --pairs 16 --threads 16 --seed 7301 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night114 f$inf vs f16 (p16 3200, seed 7301): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | diag (first 6 turns): $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night114 done" >> $R
