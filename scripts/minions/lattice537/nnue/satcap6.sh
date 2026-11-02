#!/bin/bash
# Steady-state runner test (2026-11-01): satcap3-5 ran only 22 games (~26 s, startup + tail dominated). 128 games (64 pairs, 22 at a time).
# (512) that never arrive (~180 rows/call) -> ~1.5 ms GPU-idle per ~2.3 ms call; per-player runners ~48% busy.
# Production self-match, 22 games, in-flight 256: wait 0 / 100 / 300 us x sessions 1 / 2.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; BIN=$O/minions-engine.prof; R=$O/results.txt
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
PROD="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for v in "1500|1" "0|1" "1500|2" "0|2"; do
  IFS='|' read -r w s <<< "$v"
  log=$O/satcap6_w${w}s$s.log
  ( while true; do $SMI --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $log.smi &
  sp=$!
  LATTICE_SESSIONS=$s LATTICE_WAIT_US=$w LATTICE_CUDA_GRAPH=1 LATTICE_MIN_ROWS=512 timeout 900 $BIN steps-match --a "$PROD" --b "$PROD" --n1 800 --pairs 64 \
    --threads 22 --seed 9601 --lattice-inflight 256 --openings $D/openings_even256.bin --even-bid > $log 2>&1
  kill $sp 2>/dev/null
  util=$(awk -F', ' '{u+=$1; p+=$2; n++} END {if (n) printf "GPU %.0f%%, %.0f W", u/n, p/n}' $log.smi)
  echo "$(date +%H:%M) satcap6 wait ${w}us sessions $s: $(grep '^runner:' $log | sed 's/; calls tier-1.*//' | cut -c1-220) | $util | $(grep 'A score' $log | grep -o 'in [0-9]*s')" >> $R
done
echo "$(date +%H:%M) satcap6 done" >> $R
