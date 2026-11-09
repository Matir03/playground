#!/bin/bash
# mt148 (2026-11-08): TRUE single-game measurements (STEPS_PAIR_SERIAL=1: a pair's games in turn; mt147 ran 2 at once), graphs.
# (a) 3200 / 64 + tail both seats: CPU split of lattice time (profsplit.py). (b) whole-game s/search at 3200 for 16 / 128 in flight.
# (c) fixed 10 s a move: A 512 + ifr=50 + tail vs B 64 + tail: visits per move.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.serial
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
P="$base:vprior=100:$G"
export LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1
for inf in 64 16 128; do
  tag=mt148_if$inf
  [ -f $O/$tag.done ] || { timeout 2400 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 --pairs 1 --threads 1 --seed 4801 \
    --lattice-inflight $inf --lattice-inflight-b $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) mt148 serial single game 3200 in flight $inf: $(grep '^A score' $O/$tag.log | grep -o 'in [0-9]*s') | $(python3 $S/nnue/profsplit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
tag=mt148_time10
A="secs=10:${base}+ifr=50:vprior=100:$G"; B="secs=10:$base:vprior=100:$G"
[ -f $O/$tag.done ] || { timeout 3600 $BIN steps-match --a "$A" --b "$B" --n1 3200 --n1-b 3200 --pairs 1 --threads 1 --seed 4801 \
  --lattice-inflight 512 --lattice-inflight-b 64 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
echo "$(date +%H:%M) mt148 fixed 10 s serial: A 512+ifr50 vs B 64 (1 pair): $(grep '^A score' $O/$tag.log | cut -c1-60) | $(python3 $S/nnue/t1diag.py 99 $O/$tag.jsonl | awk '{printf "%s nodes %s waits %s secs %s | ", $1, $3, $13, $39}')" >> $R
echo "$(date +%H:%M) mt148 done" >> $R
