#!/bin/bash
# ch193 (2026-11-10): kids' nodes made on the pool too (Need::Child; exact, ch192) -- run-level speed. 6 interleaved runs
# (1 pair each, new seed per run) of 3 arms, each PAIRED in-game with plain (LATTICE_CB_ALT): prepares only (ach=0, = the
# UI's ap190 setting, 0.92), prepares + children on 1 worker, on 2 workers.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.ch2
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95+wake=1"
export LATTICE_EVICT=1 LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1 LATTICE_CB_ALT=1
for r in 1 2 3 4 5 6; do
  for arm in ach0 ap1 ap2; do
    case $arm in ach0) x="cb=16+ap=1+ach=0";; ap1) x="cb=16+ap=1";; ap2) x="cb=16+ap=2";; esac
    P="${base}+$x:vprior=100:$G"; tag=ch193_${arm}_r$r
    timeout 1200 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 --pairs 1 --threads 1 --seed $((5100 + r)) --lattice-inflight 64 --lattice-inflight-b 64 \
      --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
    p=$(python3 $(dirname $0)/arms.py $O/$tag.jsonl | grep paired)
    echo "$(date +%H:%M) ch193 $arm run $r: $p | $(grep -a -c -i panick $O/$tag.log) panics" >> $R
  done
done
