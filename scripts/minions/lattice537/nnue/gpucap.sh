#!/bin/bash
# GPU capacity under self-play-like load (user 2026-11-01: how much GPU does tier 2 use; make the GPU the limit):
# self-matches (A = B, 32 games in parallel through one runner, 8 pairs, gen1365) of production qprp2 (tier 1 +
# tier-2 net) vs the cheap player (NNUE tier 2, GPU = tier-1 values only) at runner waves LATTICE_MIN_ROWS 1024
# (default) / 256 / 4096. Per run: the runner report (calls/s, rows/call, busy share, call sizes) and nvidia-smi
# utilization sampled every 2 s. Compare with t1sweep's ceiling (pipelined rows/s at the best batch).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; BIN=$O/minions-engine.slot; R=$O/results.txt
while pgrep -x night7.sh > /dev/null || pgrep -x t1sweep.sh > /dev/null || pgrep -x night6.sh > /dev/null || pgrep -x night3.sh > /dev/null; do sleep 60; done
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
PROD="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
CHEAP="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m5e/n8.bin:$G"
for v in "prod|$PROD|1024|800" "cheap1024|$CHEAP|1024|2000" "cheap256|$CHEAP|256|2000" "cheap512|$CHEAP|512|2000" "cheap4096|$CHEAP|4096|2000"; do
  IFS='|' read -r name spec mr n1 <<< "$v"
  log=$O/gpucap_$name.log; [ -s $log ] && grep -q "^runner:" $log && continue
  ( while true; do $SMI --query-gpu=utilization.gpu,power.draw,clocks.sm --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $O/gpucap_$name.smi &
  sp=$!
  LATTICE_MIN_ROWS=$mr timeout 2400 $BIN steps-match --a "$spec" --b "$spec" --n1 $n1 --pairs 8 --threads 32 --seed 9601 --lattice-inflight 16 \
    --openings $D/openings_even256.bin --even-bid > $log 2>&1
  kill $sp 2>/dev/null
  util=$(awk -F', ' '{u+=$1; p+=$2; c+=$3; n++} END {if (n) printf "GPU util %.0f%%, %.0f W, %.0f MHz (%d samples)", u/n, p/n, c/n, n}' $O/gpucap_$name.smi)
  echo "$(date +%H:%M) gpucap $name (min rows $mr, n1 $n1): $(grep '^runner:' $log | cut -c1-260) | $util | $(grep 'A score' $log | grep -o 'in [0-9]*s')" >> $R
done
echo "$(date +%H:%M) gpucap done" >> $R
