#!/bin/bash
# night113: rounds vs absolute in-flight under p16. Equal visits vs fixed 16 (p16), seed 9601, 32 pairs:
#  f128_3200 (25 rounds, 128 wide)   f64_1600 (25 rounds, 64 wide)   f32_800 (25 rounds, 32 wide; max-backup analogue scored 0.422)
cd /home/matir/playground
while pgrep -x hang112.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.dump
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for cfg in "f128_3200 128 3200" "f64_1600 64 1600" "f32_800 32 800"; do
  set -- $cfg; arm=$1; inf=$2; nv=$3; tag=n113_$arm
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow113:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$P" \
    --n1 $nv --n1-b $nv --pairs 32 --threads 16 --seed 9601 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night113 $arm (p16 equal visits $nv, A fixed $inf vs B fixed 16): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | root a/b: $(python3 $S/nnue/rootstats.py 4 $O/$tag.jsonl | cut -d' ' -f2-)" >> $R
done
echo "$(date +%H:%M) night113 done" >> $R
