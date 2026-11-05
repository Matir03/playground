#!/bin/bash
# c2132: lattice crowding at wide in-flight (night114: 256 costs 1.8x tier-2 expansions per turn) -- does a smaller tier-2 exploration
# constant (t1x c2) for the wide player help? p16 3200 equal visits vs fixed 16 (default c2), seed 7301, 16 pairs, with diagnostics.
# A = 256 in flight + tail, c2 x0.5 and x0.25 of the default.
cd /home/matir/playground
while pgrep -x rep131.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$D/bin/minions-engine.ui
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"
C2=${C2:-1.5}
for f in 0.5 0.25; do
  c=$(python3 -c "print($C2 * $f)"); tag=c132_f$f
  A="$base+tail=0.95+c2=$c:vprior=100:$G"
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 3200 --n1-b 3200 \
    --pairs 16 --threads 16 --seed 7301 --lattice-inflight 256 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) c2132 A 256 in flight c2 $c vs B 16 default (p16 3200, seed 7301): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | diag: $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s expand_rows %s secs %s | ", $1, $15, $37}')" >> $R
done
echo "$(date +%H:%M) c2132 done" >> $R
