#!/bin/bash
# Saturation capacity (user 2026-11-01: t1 visits should be parallel enough that the GPU is the limit, near the
# ~170k rows/s t1sweep ceiling, for cheap AND production). Self-matches (A = B, gen1365), 22 games in parallel (11
# pairs) x per-game in-flight tier-1 visits {16, 64, 256}, CUDA graphs on, LATTICE_MIN_ROWS 512 (t1sweep optimum),
# 800 visits. Per arm: runner rows/s + rows/call (runner report), nvidia-smi util / W / MHz, and whole-box CPU busy %
# (/proc/stat) -> is the limit GPU or CPU, and how far from 170k. Arms: cheap at 3 in-flight levels; cheap gw=1 (GPU
# values every widened turn: uses the idle GPU instead of NNUE-only children); cheap slot walk (s3, slv); prod 16/64.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; BIN=$O/minions-engine.slot; R=$O/results.txt
while pgrep -x night5.sh > /dev/null; do sleep 60; done
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
# Game threads 11 (one NNUE walker per full core; the 185H is 6P(HT)+8E+2LPE = 16 cores / 22 threads, LP-E slow). Core scaling first: k concurrent single-thread walk benches (CPU only, nothing else
# running) -> total turns/s by k; where it stops scaling = the effective NNUE cores.
TB=$(ls target-ts2/release/deps/minions_engine-6e2606f274fff646)
if ! grep -q "satcap cores" $R; then
  line=""
  for k in 1 2 4 6 8 11 14 16 22; do
    for i in $(seq $k); do CHEAP_NET=$PWD/$O/m5e/n8.bin CHEAP_POS=$PWD/$O/lost_pos.bin CHEAP_N=60 CHEAP_TURNS=256 $TB walk_throughput --ignored --nocapture > $O/satcap_core_$k.$i 2>&1 & done
    wait
    tot=$(cat $O/satcap_core_$k.* | grep -o '[0-9]* turns/s' | awk '{s+=$1} END {print s}')
    line="$line k$k ${tot}"
    rm -f $O/satcap_core_$k.*
  done
  echo "$(date +%H:%M) satcap cores (total walk turns/s with k concurrent single-thread benches):$line" >> $R
  # pinned: walker i on vCPU 2i (one per reported core; the user expects pinning to work in WSL)
  line=""
  for k in 6 8 11; do
    for i in $(seq 0 $((k - 1))); do taskset -c $((2 * i)) env CHEAP_NET=$PWD/$O/m5e/n8.bin CHEAP_POS=$PWD/$O/lost_pos.bin CHEAP_N=60 CHEAP_TURNS=256 $TB walk_throughput --ignored --nocapture > $O/satcap_core_$k.$i 2>&1 & done
    wait
    tot=$(cat $O/satcap_core_$k.* | grep -o '[0-9]* turns/s' | awk '{s+=$1} END {print s}')
    per=$(cat $O/satcap_core_$k.* | grep -o '[0-9]* turns/s' | awk '{printf "%s%d", (NR>1?",":""), $1/1000}')
    line="$line k$k ${tot} (k/s per vCPU 0,2,..: $per)"
    rm -f $O/satcap_core_$k.*
  done
  echo "$(date +%H:%M) satcap cores PINNED to even vCPUs:$line" >> $R
fi
PROD="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
cpu() { awk '/^cpu / {print $2+$3+$4+$6+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat; }
for v in "c16|pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G|16" "c64|pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G|64" "c256|pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G|256" \
         "cgw64|pw=16/0.5:cheap=$W,gw=1@$O/m5e/n8.bin:$G|64" "cslot64|pw=16/0.5:cheap=$W,slot=$O/s3/slot.bin,slv=1@$O/m5e/n8.bin:$G|64" \
         "p16|$PROD|16" "p64|$PROD|64"; do
  IFS='|' read -r name spec inf <<< "$v"
  log=$O/satcap_$name.log; [ -s $log ] && grep -q "^runner:" $log && continue
  ( while true; do $SMI --query-gpu=utilization.gpu,power.draw,clocks.sm --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $O/satcap_$name.smi &
  sp=$!
  read b0 t0 <<< "$(cpu)"
  LATTICE_CUDA_GRAPH=1 LATTICE_MIN_ROWS=512 timeout 1500 $BIN steps-match --a "$spec" --b "$spec" --n1 800 --pairs 11 --threads 11 --seed 9601 \
    --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid > $log 2>&1
  read b1 t1 <<< "$(cpu)"
  kill $sp 2>/dev/null
  util=$(awk -F', ' '{u+=$1; p+=$2; c+=$3; n++} END {if (n) printf "GPU %.0f%%, %.0f W, %.0f MHz", u/n, p/n, c/n}' $O/satcap_$name.smi)
  echo "$(date +%H:%M) satcap $name (in-flight $inf, 11 games at a time, 800 visits): $(grep '^runner:' $log | cut -c1-120) | $util | CPU $(( 100 * (b1 - b0) / (t1 - t0 + 1) ))% | $(grep 'A score' $log | grep -o 'in [0-9]*s')" >> $R
done
echo "$(date +%H:%M) satcap done" >> $R
