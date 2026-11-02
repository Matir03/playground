#!/bin/bash
# satcap3: production saturation (from satcap.sh). Saturation capacity (user 2026-11-01: t1 visits should be parallel enough that the GPU is the limit, near the
# ~170k rows/s t1sweep ceiling, for cheap AND production). Self-matches (A = B, gen1365), 22 games in parallel (11
# pairs) x per-game in-flight tier-1 visits {16, 64, 256}, CUDA graphs on, LATTICE_MIN_ROWS 512 (t1sweep optimum),
# 800 visits. Per arm: runner rows/s + rows/call (runner report), nvidia-smi util / W / MHz, and whole-box CPU busy %
# (/proc/stat) -> is the limit GPU or CPU, and how far from 170k. Arms: cheap at 3 in-flight levels; cheap gw=1 (GPU
# values every widened turn: uses the idle GPU instead of NNUE-only children); cheap slot walk (s3, slv); prod 16/64.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; BIN=$O/minions-engine.vl; R=$O/results.txt
while pgrep -x night13.sh > /dev/null; do sleep 60; done
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
PROD="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
cpu() { awk '/^cpu / {print $2+$3+$4+$6+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat; }
# satcap3 (2026-11-01 evening): production at higher in-flight and more games -- does runner throughput (rows/s,
# 56k at p64 with the runner 82% busy) keep rising with bigger calls, or does per-call overhead cap it?
# + LATTICE_SESSIONS=2 (two runner threads per player: prep of one call overlaps the other's GPU run, two streams)
for v in "p64g11|$PROD|64|11|512|1" "p256g11|$PROD|256|11|512|1" "p64g22|$PROD|64|22|512|1" "p256g22|$PROD|256|22|512|1" "p256g22m2k|$PROD|256|22|2048|1" \
         "p64g22s2|$PROD|64|22|512|2" "p256g22s2|$PROD|256|22|512|2"; do
  IFS='|' read -r name spec inf games mr sess <<< "$v"
  log=$O/satcap3_$name.log; [ -s $log ] && grep -q "^runner:" $log && continue
  ( while true; do $SMI --query-gpu=utilization.gpu,power.draw,clocks.sm --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $O/satcap3_$name.smi &
  sp=$!
  read b0 t0 <<< "$(cpu)"
  LATTICE_SESSIONS=$sess LATTICE_CUDA_GRAPH=1 LATTICE_MIN_ROWS=$mr timeout 1500 $BIN steps-match --a "$spec" --b "$spec" --n1 800 --pairs 11 --threads $games --seed 9601 \
    --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid > $log 2>&1
  read b1 t1 <<< "$(cpu)"
  kill $sp 2>/dev/null
  util=$(awk -F', ' '{u+=$1; p+=$2; c+=$3; n++} END {if (n) printf "GPU %.0f%%, %.0f W, %.0f MHz", u/n, p/n, c/n}' $O/satcap3_$name.smi)
  echo "$(date +%H:%M) satcap3 $name (in-flight $inf, $games games at a time, min rows $mr, sessions $sess, 800 visits): $(grep '^runner:' $log | cut -c1-330) | $util | CPU $(( 100 * (b1 - b0) / (t1 - t0 + 1) ))% | $(grep 'A score' $log | grep -o 'in [0-9]*s')" >> $R
done
echo "$(date +%H:%M) satcap3 done" >> $R
