#!/bin/bash
# rp140: spread concurrent root widenings over reuse starts (rp: a widening starts from a child's partial turn) to ease lattice crowding.
# p16 3200 equal visits, A 128 in flight + tail with rp 0.5 / 0.75 vs B 16 default (rp 0.25), seed 2222 (128+tail there: 0.492), 32 pairs, diag.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$D/bin/minions-engine.ui
B="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for rp in 0.5 0.75; do
  tag=rp140_$rp
  A="pw=16/0.5:quickp:t1x=bp=16+rp=$rp+rl=2+take=1+dp=1+si=1+tail=0.95:vprior=100:$G"
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 3200 --n1-b 3200 \
    --pairs 32 --threads 16 --seed 2222 --lattice-inflight 128 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) rp140 A 128+tail rp $rp vs B 16 rp .25 (p16 3200, seed 2222): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | diag: $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s expand_rows %s secs %s | ", $1, $15, $37}')" >> $R
done
echo "$(date +%H:%M) rp140 done" >> $R
