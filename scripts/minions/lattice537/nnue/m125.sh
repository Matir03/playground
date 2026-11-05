#!/bin/bash
# m125: root-parallel at equal single-game time (rp124 speeds at 3200: rpar 1 1.63 s, 2 1.05, 4 0.62, 8 0.45 -> visits x1.55 / x2.6 / x3.6).
# A rpar K at the time-matched budget vs B rpar 1 at 3200; p16 tail .95, in flight 16, seed 9601, 32 pairs.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.rpar
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
B="$base:vprior=100:$G"
for cfg in "2 4900" "4 8300" "8 11500"; do
  set -- $cfg; k=$1; na=$2; tag=m125_k$k; A="$base+rpar=$k:vprior=100:$G"
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow125:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" \
    --n1 $na --n1-b 3200 --pairs 32 --threads 16 --seed 9601 --lattice-inflight 16 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m125 rpar $k at $na vs rpar 1 at 3200 (~equal single-game time, p16): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) m125 done" >> $R
