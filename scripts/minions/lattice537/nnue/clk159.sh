#!/bin/bash
# clk159 (2026-11-09): clk153 rerun with the GPU clocks LOCKED by the user (nvidia-smi -lgc; idle 2400 MHz), throttle reasons logged.
# 0.53 / 0.93 / 1.75 ms at 16 / 64 / 128 in flight (mt148) -- same work, so the GPU itself ran slower. Rerun the three serial single
# games logging GPU clocks every second, to tie replay time to clocks.
cd /home/matir/playground

source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.cur
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95:vprior=100:$G"
export LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1
for inf in 16 64 128; do
  tag=clk159_if$inf
  nvidia-smi.exe --query-gpu=clocks.sm,clocks.mem,power.draw,utilization.gpu,temperature.gpu --format=csv,noheader,nounits -l 1 > $O/$tag.clk 2>/dev/null &
  sp=$!
  timeout 1200 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 --pairs 1 --threads 1 --seed 4801 --lattice-inflight $inf --lattice-inflight-b $inf \
    --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  kill $sp 2>/dev/null
  clk=$(tr -d '\r' < $O/$tag.clk | awk -F', ' '{s+=$1; m+=$2; p+=$3; u+=$4; t+=$5; n++} END {printf "sm %.0f MHz mem %.0f MHz %.1f W util %.0f%% temp %.0f C (n %d)", s/n, m/n, p/n, u/n, t/n, n}')
  rep=$(grep -a "graph ms/replay" $O/$tag.log | tail -1 | sed 's/^ *//')
  echo "$(date +%H:%M) clk159 in flight $inf: $(grep '^A score' $O/$tag.log | grep -o 'in [0-9]*s') | $clk | $rep" >> $R
done
echo "$(date +%H:%M) clk159 done" >> $R
