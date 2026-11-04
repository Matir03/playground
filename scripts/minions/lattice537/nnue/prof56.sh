#!/bin/bash
# prof56: call graph with the exact DP realizer on (STEPS_DP_REALIZE=1) and nh=1: allocation sites for the arena work.
# frame-pointer build after t2curve (building would perturb the tput30 A/B), lattice-gen 150 s, perf -g 40 s,
# fpcg.py inclusive shares + allocation callers (flat profile: stats_with+apply_log 13.6%, allocator ~13%, legality ~17%).
cd /home/matir/playground
while pgrep -x tput56.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
CARGO_PROFILE_RELEASE_DEBUG=line-tables-only RUSTFLAGS="-C force-frame-pointers=yes" CARGO_TARGET_DIR=target-fp nice -n 5 cargo build --release -p minions-engine > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=target-fp/release/minions-engine
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
rm -rf $SP/lg_p56; log=$O/prof56.log
STEPS_DP_REALIZE=1 STEPS_PLAN_NO_HANDOFF=1 timeout 400 $BIN lattice-gen --out $SP/lg_p56 --onnx $G --secs 150 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
  --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
  --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
sleep 80
P=$(ps -eo pid,comm,args | awk '$2 ~ /^minions-engine/ && /lg_p56/ {print $1}' | head -1)
perf record -F 149 -g -p $P -o $SP/p56.perf -- sleep 40 > /dev/null 2>&1
wait
perf script -i $SP/p56.perf -F ip 2>/dev/null > $SP/p56_cg.txt
mm=$(perf script -i $SP/p56.perf --show-mmap-events 2>/dev/null | grep "MMAP2.*r-xp.*target-fp/release/minions-engine" | head -1)
L=$(echo "$mm" | grep -o "\[0x[0-9a-f]*" | tr -d '[' | sed 's/0x//'); OFF=$(echo "$mm" | grep -o "@ 0x[0-9a-f]*" | sed 's/@ 0x//')
V=$(readelf -lW $BIN | grep "LOAD.*R E" | awk '{print $2, $3}')
DELTA=$(python3 -c "o=int('$OFF',16); po,pv='$V'.split(); print(hex(o+int(pv,16)-int(po,16))[2:])")
python3 scripts/minions/lattice537/nnue/fpcg.py $BIN $SP/p56_cg.txt $L $DELTA > $O/prof56.prof 2>&1
echo "$(date +%H:%M) prof56: $(grep 'self-play totals' $log | cut -c1-100) | $(head -1 $O/prof56.prof) | profile in nnue8/prof56.prof" >> $R
rm -rf $SP/lg_p56
echo "$(date +%H:%M) prof56 done" >> $R
for a in "Lattice::prepare" "Lattice::child" "Lattice::stats" "steps::attack_part_fast"; do
  python3 scripts/minions/lattice537/nnue/fpcg_under.py $BIN $SP/p56_cg.txt $L $DELTA "$a" 20 >> $O/prof56.prof 2>&1
done
python3 scripts/minions/lattice537/nnue/fpline.py $BIN $SP/p56_cg.txt $L $DELTA 50 >> $O/prof56.prof 2>&1
echo "$(date +%H:%M) prof56 breakdowns appended" >> $R
