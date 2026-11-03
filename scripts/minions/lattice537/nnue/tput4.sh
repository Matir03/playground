#!/bin/bash
# Hybrid tier-1 throughput (2026-11-03): production self-play (GPU tier 2, qprp2) is GPU-bound; the cheap NNUE player is
# CPU-bound with the GPU 85-95% idle. Run both at once: production lattice-gen (240 s) alone, then beside the cheap
# bench (real TRT evaluator, rx=1 fc=1, 10 threads). Total tier-1 values/s = the box's achievable t1 rate.
cd /home/matir/playground
while pgrep -x night61.sh > /dev/null || pgrep -x n8narrow.sh > /dev/null || pgrep -x night64.sh > /dev/null; do sleep 15; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; BIN=$O/minions-engine.ceil; R=$O/results.txt; T=$O/ceil_bench.test
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
prod() { # $1 tag
  rm -rf $SP/lg_$1
  timeout 900 $BIN lattice-gen --out $SP/lg_$1 --onnx $G --secs 240 --start-turn-mean 10 --seed 4242 \
    --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 8 --ramp-secs 60 \
    --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf \
    --quick --quick-visited-plain --reuse-p 0.5 --reuse-level 2 > $O/tput4_$1.log 2>&1
  rm -rf $SP/lg_$1
}
cheap() { # $1 tag, $2 threads
  LATTICE_CUDA_GRAPH=1 CEIL_ONNX=$G CHEAP_NET=$O/m6e512/n8.bin CEIL_POS=$O/game_pool3.bin CEIL_THREADS=$2 CEIL_N=1200 \
    CEIL_OPTS="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,rx=1,fc=1" timeout 260 $T --ignored --nocapture t1_cpu_ceiling > $O/tput4_cheap_$1.log 2>&1
}
smi() { ( while true; do $SMI --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $O/tput4_$1.smi & echo $!; }
util() { awk -F', ' '{u+=$1; p+=$2; n++} END {if (n) printf "GPU %.0f%%, %.0f W", u/n, p/n}' $O/tput4_$1.smi; }
sp=$(smi alone); prod alone; kill $sp
echo "$(date +%H:%M) tput4 production alone (qprp2, 240 s): $(grep 'self-play totals' $O/tput4_alone.log | cut -c1-110) | $(util alone)" >> $R
sp=$(smi both); cheap both 10 & cp=$!; prod both; wait $cp; kill $sp
echo "$(date +%H:%M) tput4 production beside cheap: $(grep 'self-play totals' $O/tput4_both.log | cut -c1-110) | cheap (10 thr, killed at 260 s if unfinished): $(grep 't1 ceiling' $O/tput4_cheap_both.log | sed 's/.*opts [^:]*: //' | cut -c1-110) | $(util both)" >> $R
echo "$(date +%H:%M) tput4 done" >> $R
