#!/bin/bash
# profbench.sh BUDGET [ANCESTOR...]: call-graph profile of steps-exact-bench on xcorpus45 with the frame-pointer build
# (target-fp; build it first), through fpcg.py (inclusive) and fpcg_under.py (per ANCESTOR).
cd /home/matir/playground
B=target-fp/release/minions-engine; X=data/models/minions/lattice537/nnue8/xcorpus45
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
b=${1:-1000}; shift
perf record -F 999 -g -o $SP/pb.perf $B steps-exact-bench --corpus $X/q.bin --budget $b > /dev/null 2>&1
perf script -i $SP/pb.perf -F ip 2>/dev/null > $SP/pb_cg.txt
mm=$(perf script -i $SP/pb.perf --show-mmap-events 2>/dev/null | grep "MMAP2.*r-xp.*target-fp/release/minions-engine" | head -1)
L=$(echo "$mm" | grep -o "\[0x[0-9a-f]*" | tr -d '[' | sed 's/0x//'); OFF=$(echo "$mm" | grep -o "@ 0x[0-9a-f]*" | sed 's/@ 0x//')
V=$(readelf -lW $B | grep "LOAD.*R E" | awk '{print $2, $3}')
DELTA=$(python3 -c "o=int('$OFF',16); po,pv='$V'.split(); print(hex(o+int(pv,16)-int(po,16))[2:])")
python3 scripts/minions/lattice537/nnue/fpcg.py $B $SP/pb_cg.txt $L $DELTA | sed -n '/inclusive/,$p' | head -45
for a in "$@"; do python3 scripts/minions/lattice537/nnue/fpcg_under.py $B $SP/pb_cg.txt $L $DELTA "$a" 25; done
