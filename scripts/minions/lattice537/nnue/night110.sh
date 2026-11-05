#!/bin/bash
# night110 (user 2026-11-05 01:00: scale in-flight without losing strength, overnight). p16 backup (scales with visits), 3200 visits,
# equal-visit matches vs B = fixed 16 in flight p16, seed 9601, 32 pairs; root stats per arm (rootstats.py). Arms:
#  f64   fixed 64 (p16 baseline; under max 0.562)
#  r25   ramp R25 max 256
#  wx8   fixed 64 + wxr 8 (selections below a node capped at done/8, extras widen)
#  r12w8 ramp R12 max 256 + wxr 8
#  r25w4 ramp R25 max 256 + wxr 4
cd /home/matir/playground
while pgrep -x m109.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.wx
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"
for cfg in "f64 64 -" "r25 256 +ifr=25" "wx8 64 +wxr=8" "r12w8 256 +ifr=12+wxr=8" "r25w4 256 +ifr=25+wxr=4"; do
  set -- $cfg; arm=$1; inf=$2; x=$3; [ "$x" = - ] && x=""; tag=n110_$arm
  A="$base$x:vprior=100:$G"
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 3200 --n1-b 3200 \
    --pairs 32 --threads 16 --seed 9601 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night110 $arm (p16 3200 equal visits, A in flight $inf$x vs B fixed 16): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | root a/b (kids, top share, value, n): $(python3 $S/nnue/rootstats.py 4 $O/$tag.jsonl | cut -d' ' -f2-)" >> $R
done
echo "$(date +%H:%M) night110 done" >> $R
