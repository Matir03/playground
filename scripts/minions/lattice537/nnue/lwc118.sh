#!/bin/bash
# lwc118: cap widenings in flight per tier-1 node (t1x lwc=K) so wide in-flight spreads over child lattices instead of crowding the root
# lattice. p16 3200 equal visits vs fixed 16, seed 7301, 16 pairs, with diagnostics; tail 0.95 on A. Arms: 256 lwc 8 / 16 / 32; 128 lwc 16.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.lwc
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"
for cfg in "256 8" "256 16" "256 32" "128 16"; do
  set -- $cfg; inf=$1; k=$2; tag=l118_f${inf}_k$k
  A="$base+lwc=$k+tail=0.95:vprior=100:$G"
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow118:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" \
    --n1 3200 --n1-b 3200 --pairs 16 --threads 16 --seed 7301 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) lwc118 A fixed $inf lwc $k tail .95 vs fixed 16 (p16 3200, seed 7301): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | diag: $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s expand_rows %s waits %s depth %s secs %s | ", $1, $15, $13, $5, $23}')" >> $R
done
echo "$(date +%H:%M) lwc118 done" >> $R
