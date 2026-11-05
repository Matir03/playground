#!/bin/bash
# sg100 (user: make the most of the GPU in a single game, e.g. human vs engine): single-game in-flight scaling.
# One game at a time (--threads 1, 2 pairs = 4 games, seed fixed), both players the production spec (si on), 800 visits,
# --lattice-inflight 16 / 32 / 64 / 128: seconds per turn (scaling curve) and GPU use. Equal-time strength follows (sg101).
cd /home/matir/playground
while pgrep -x wave99.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$D/bin/minions-engine.cycle
P="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for inf in 16 32 64 128; do
  tag=g100_sg_if$inf
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 3600 $BIN steps-match --a "$P" --b "$P" --n1 800 --pairs 2 --threads 1 --seed 777 \
    --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 &
  pid=$!; sleep 60; gpu=$(nvidia-smi.exe --query-gpu=utilization.gpu,power.draw,clocks.sm --format=csv,noheader 2>/dev/null | tr -d '\r'); wait $pid
  echo "$(date +%H:%M) sg100 single game, in flight $inf, 800 visits: s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ') | GPU at 60 s: $gpu | $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log | cut -c1-100)" >> $R
done
echo "$(date +%H:%M) sg100 done" >> $R
