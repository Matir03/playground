#!/bin/bash
# frr133: returns-only freshness in quick mode (t1x frr=1) against lattice crowding. p16 3200 equal visits vs fixed 16 default, seed 7301,
# 16 pairs, diagnostics. A: 256 + tail + frr; 64 + tail + frr; 16 + frr (does frr alone change play).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.frr
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"
for cfg in "256 +tail=0.95+frr=1" "64 +tail=0.95+frr=1" "16 +frr=1"; do
  set -- $cfg; inf=$1; x=$2; tag=f133_if$inf
  A="$base$x:vprior=100:$G"
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow133:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" \
    --n1 3200 --n1-b 3200 --pairs 16 --threads 16 --seed 7301 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) frr133 A $inf$x vs B 16 (p16 3200, seed 7301): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | diag: $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s expand_rows %s waits %s secs %s | ", $1, $15, $13, $37}')" >> $R
done
echo "$(date +%H:%M) frr133 done" >> $R
