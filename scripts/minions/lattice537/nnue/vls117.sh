#!/bin/bash
# vls117: lattice crowding fix (t1x vls=s: weight of an in-flight tier-2 descent in the quick stats, default 1). p16 3200 equal visits vs
# fixed 16 (default vls), seed 7301 16 pairs with diagnostics (expand rows per search), then the best at seed 9601 32 pairs.
cd /home/matir/playground
while pgrep -x m116.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.vls
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"
for cfg in "256 0" "256 0.25" "64 0" "16 0"; do
  set -- $cfg; inf=$1; v=$2; tag=v117_f${inf}_v$v
  A="$base+vls=$v:vprior=100:$G"
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow117:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" \
    --n1 3200 --n1-b 3200 --pairs 16 --threads 16 --seed 7301 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) vls117 A fixed $inf vls $v vs fixed 16 (p16 3200, seed 7301): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | diag: $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s expand_rows %s waits %s kids %s secs %s | ", $1, $15, $13, $21, $23}')" >> $R
done
echo "$(date +%H:%M) vls117 done" >> $R
