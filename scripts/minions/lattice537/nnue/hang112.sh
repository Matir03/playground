#!/bin/bash
# hang112: reproduce the m109b hang (seed 9601 chunk 0, pair 12, A = ramp p16 6400 moving first) with STEPS_SLOW_DUMP (start position of
# any search over 120 s saved) and a 25-minute cap. Same args as m109b's chunk 0 (16 pairs, 16 threads).
cd /home/matir/playground
while pgrep -x sp111.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
B="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
A="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+ifr=12:vprior=100:$G"
mkdir -p $O/hang112
STEPS_SLOW_DUMP=$O/hang112/slow:120 STEPS_SLOW_TURN_SECS=60 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 1500 $O/minions-engine.dump steps-match \
  --a "$A" --b "$B" --n1 6400 --n1-b 3200 --pairs 16 --threads 16 --seed 9601 --lattice-inflight 256 --lattice-inflight-b 16 \
  --openings $D/openings_even256.bin --even-bid --game-log $O/hang112/games.jsonl > $O/hang112/log 2>&1
echo "$(date +%H:%M) hang112 exit $?: dumps $(ls $O/hang112/slow_* 2>/dev/null | wc -l), games $(wc -l < $O/hang112/games.jsonl), slow lines $(grep -c 'slow search' $O/hang112/log)" >> $R
