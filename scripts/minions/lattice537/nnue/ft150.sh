#!/bin/bash
# ft150 (2026-11-08): fixed-time single-game strength, SERIAL games (STEPS_PAIR_SERIAL=1, threads 1: concurrency would saturate the
# GPU and hide the latency in-flight buys). 2 s a move: A 512 + ramp ifr=50 + tail vs B fixed 64 + tail, p16, seed 4801, 16 pairs.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.serial
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
A="secs=2:${base}+ifr=50:vprior=100:$G"; B="secs=2:$base:vprior=100:$G"
export LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1
tag=ft150
[ -f $O/$tag.done ] || { timeout 10800 $BIN steps-match --a "$A" --b "$B" --n1 3200 --n1-b 3200 --pairs 16 --threads 1 --seed 4801 \
  --lattice-inflight 512 --lattice-inflight-b 64 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
echo "$(date +%H:%M) ft150 fixed 2 s/move serial: A 512+ifr50 vs B 64 (16 pairs, seed 4801): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | $(python3 $S/nnue/t1diag.py 99 $O/$tag.jsonl | awk '{printf "%s nodes %s secs %s | ", $1, $3, $39}')" >> $R
echo "$(date +%H:%M) ft150 done" >> $R
