#!/bin/bash
# Tier-2 CPU call-graph profile under the new cycle config (2026-11-04: rp 0.25, in-flight 16, 3 sessions, no walks):
# frame-pointer build after t2curve (building would perturb the tput30 A/B), lattice-gen 150 s, perf -g 40 s,
# fpcg.py inclusive shares + allocation callers (flat profile: stats_with+apply_log 13.6%, allocator ~13%, legality ~17%).
cd /home/matir/playground
while pgrep -x tput30.sh > /dev/null || pgrep -x t2curve.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
RUSTFLAGS="-C force-frame-pointers=yes" CARGO_TARGET_DIR=target-fp nice -n 5 cargo build --release -p minions-engine > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=target-fp/release/minions-engine
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
rm -rf $SP/lg_p31; log=$O/prof31.log
timeout 400 $BIN lattice-gen --out $SP/lg_p31 --onnx $G --secs 150 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
  --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
  --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
sleep 80
P=$(ps -eo pid,comm,args | awk '$2 ~ /^minions-engine/ && /lg_p31/ {print $1}' | head -1)
perf record -F 149 -g -p $P -o $SP/p31.perf -- sleep 40 > /dev/null 2>&1
wait
perf script -i $SP/p31.perf -F ip 2>/dev/null > $SP/p31_cg.txt
mm=$(perf script -i $SP/p31.perf --show-mmap-events 2>/dev/null | grep "MMAP2.*r-xp.*target-fp/release/minions-engine" | head -1)
L=$(echo "$mm" | grep -o "\[0x[0-9a-f]*" | tr -d '[' | sed 's/0x//'); OFF=$(echo "$mm" | grep -o "@ 0x[0-9a-f]*" | sed 's/@ 0x//')
V=$(readelf -lW $BIN | grep "LOAD.*R E" | awk '{print $2, $3}')
DELTA=$(python3 -c "o=int('$OFF',16); po,pv='$V'.split(); print(hex(o+int(pv,16)-int(po,16))[2:])")
python3 scripts/minions/lattice537/nnue/fpcg.py $BIN $SP/p31_cg.txt $L $DELTA > $O/prof31.prof 2>&1
echo "$(date +%H:%M) prof31: $(grep 'self-play totals' $log | cut -c1-100) | $(head -1 $O/prof31.prof) | profile in nnue8/prof31.prof" >> $R
rm -rf $SP/lg_p31
echo "$(date +%H:%M) prof31 done" >> $R
