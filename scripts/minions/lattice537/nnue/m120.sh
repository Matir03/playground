#!/bin/bash
# m120: equal single-game time under p16 (the human-vs-engine question): A fixed 64 + tail .95 at 5600 visits (sg116: 3.15 s per 3200 ->
# ~5.5 s) vs B fixed 16 at 3200 (5.49 s). Seed 9601, 32 pairs. Then the same at 1600 scale: A fixed 32 + tail at 2400 vs B 16 at 1600.
cd /home/matir/playground
while pgrep -x sgq119.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.lwc
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"; A="$base+tail=0.95:vprior=100:$G"
for cfg in "a 5600 3200 64" "b 2400 1600 32"; do
  set -- $cfg; arm=$1; na=$2; nb=$3; inf=$4; tag=m120$arm
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow120:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" \
    --n1 $na --n1-b $nb --pairs 32 --threads 16 --seed 9601 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m120$arm (p16, A fixed $inf + tail at $na vs B fixed 16 at $nb, ~equal single-game time): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) m120 done" >> $R
