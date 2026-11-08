#!/bin/bash
# mt147 (2026-11-08): single-game measurements for the lattice-concurrency design and fixed-time UI play, CUDA graphs, threads 1.
# (a) UI config 3200 / 64 + tail, both seats: CPU split of lattice time (profsplit.py: prepare vs stats vs rest).
# (b) fixed 10 s a move: A 512 in flight + ramp ifr=50 + tail vs B 64 + tail -- visits per move and seconds, 1 pair.
cd /home/matir/playground
while pgrep -x et146.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$D/bin/minions-engine.ui.new
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
P="$base:vprior=100:$G"
tag=mt147a
[ -f $O/$tag.done ] || { LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 1800 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 \
  --pairs 1 --threads 1 --seed 4801 --lattice-inflight 64 --lattice-inflight-b 64 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
echo "$(date +%H:%M) mt147a single game 3200/64+tail CPU split: $(python3 $S/nnue/profsplit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
tag=mt147b
A="secs=10:${base}+ifr=50:vprior=100:$G"; B="secs=10:$base:vprior=100:$G"
[ -f $O/$tag.done ] || { LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 3600 $BIN steps-match --a "$A" --b "$B" --n1 3200 --n1-b 3200 \
  --pairs 1 --threads 1 --seed 4801 --lattice-inflight 512 --lattice-inflight-b 64 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
echo "$(date +%H:%M) mt147b fixed 10 s: A 512+ifr50 vs B 64 (1 pair): $(grep '^A score' $O/$tag.log | cut -c1-60) | $(python3 $S/nnue/t1diag.py 99 $O/$tag.jsonl | awk '{printf "%s nodes %s waits %s secs %s | ", $1, $3, $13, $39}')" >> $R
echo "$(date +%H:%M) mt147 done" >> $R
