#!/bin/bash
# End-to-end tier-1 throughput with the GPU in the loop (2026-11-03, user: show the maximum t1 throughput). Cheap vs
# cheap self-play-style matches (32 concurrent games, 800 visits, in-flight 16, CUDA graphs): runner rows/s = tier-1
# values/s, GPU util, CPU. GPU-free ceilings (t1_cpu_ceiling, 20 threads): default ~4k, rx1+slot+pwi4 15.6k,
# rx1+slot+wod 24.2k; GPU ceiling ~158k rows/s at 512-row graph batches (t1sweep).
cd /home/matir/playground
while pgrep -x night58.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; BIN=$O/minions-engine.ceil; R=$O/results.txt
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
cpu() { awk '/^cpu / {print $2+$3+$4+$6+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat; }
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
for v in "default_m6e|pw=16/0.5:cheap=$W@$O/m6e/n8.bin:$G" \
         "rx1_m6e|pw=16/0.5:cheap=$W,rx=1@$O/m6e/n8.bin:$G" \
         "fc3x64_m6e|pw=16/0.5:cheap=$W,rx=1,fc=3,fxt=64@$O/m6e/n8.bin:$G" \
         "fc3_slot_pwi4|pw=16/0.5:cheap=$W,rx=1,fc=3,fxt=64,pwi=4,slot=$O/s3/slot.bin@$O/m5e/n8.bin:$G" \
         "fc3_slot_wod|pw=16/0.5:cheap=$W,rx=1,fc=3,fxt=64,wod=1,slot=$O/s3/slot.bin@$O/m5e/n8.bin:$G" \
         "slot_pwi4|pw=16/0.5:cheap=$W,rx=1,pwi=4,slot=$O/s3/slot.bin@$O/m5e/n8.bin:$G" \
         "slot_wod|pw=16/0.5:cheap=$W,rx=1,wod=1,slot=$O/s3/slot.bin@$O/m5e/n8.bin:$G"; do
  IFS='|' read -r name spec <<< "$v"
  log=$O/tput1_$name.log; [ -s $log ] && grep -q "^runner:" $log && continue
  ( while true; do $SMI --query-gpu=utilization.gpu,power.draw,clocks.sm --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $O/tput1_$name.smi &
  sp=$!
  read b0 t0 <<< "$(cpu)"; s0=$(date +%s.%N)
  LATTICE_CUDA_GRAPH=1 timeout 1200 $BIN steps-match --a "$spec" --b "$spec" --n1 800 --pairs 16 --threads 32 --seed 9601 \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid > $log 2>&1
  read b1 t1 <<< "$(cpu)"; s1=$(date +%s.%N)
  kill $sp 2>/dev/null
  util=$(awk -F', ' '{u+=$1; p+=$2; c+=$3; n++} END {if (n) printf "GPU %.0f%%, %.0f W, %.0f MHz", u/n, p/n, c/n}' $O/tput1_$name.smi)
  echo "$(date +%H:%M) tput1 $name (32 games, 800 visits, in-flight 16): $(grep '^runner:' $log | cut -c1-150) | $util | CPU $(( 100 * (b1 - b0) / (t1 - t0 + 1) ))% | wall $(echo "$s1 - $s0" | bc | cut -d. -f1)s | $(grep 'A score' $log | grep -o 'in [0-9]*s')" >> $R
done
echo "$(date +%H:%M) tput1 done" >> $R
