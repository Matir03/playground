#!/bin/bash
# Production CPU profile after the fast-realizer memo (2026-11-03): frame-pointer build (target-fp), qprp2 lattice-gen
# 120 s, perf -g 30 s; memo hit rate + allocation callers + inclusive shares (fpcg.py). Then STEPS_KR_MEMO=0 for contrast.
cd /home/matir/playground
while pgrep -x night68.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=target-fp/release/minions-engine
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
for memo in 1 0; do
  rm -rf $SP/lg_t7; log=$O/tput7_memo$memo.log
  STEPS_KR_MEMO=$memo timeout 400 $BIN lattice-gen --out $SP/lg_t7 --onnx $G --secs 120 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 8 --ramp-secs 30 --random-handicap \
    --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.5 --reuse-level 2 > $log 2>&1 &
  sleep 60
  P=$(ps -eo pid,comm,args | awk '$2 ~ /^minions-engine/ && /lg_t7/ {print $1}' | head -1)
  perf record -F 149 -g -p $P -o $SP/t7.perf -- sleep 30 > /dev/null 2>&1
  wait
  perf script -i $SP/t7.perf -F ip 2>/dev/null > $SP/t7_cg.txt
  mm=$(perf script -i $SP/t7.perf --show-mmap-events 2>/dev/null | grep "MMAP2.*r-xp.*target-fp/release/minions-engine" | head -1)
  L=$(echo "$mm" | grep -o "\[0x[0-9a-f]*" | tr -d '[' | sed 's/0x//'); OFF=$(echo "$mm" | grep -o "@ 0x[0-9a-f]*" | sed 's/@ 0x//')
  V=$(readelf -lW $BIN | grep "LOAD.*R E" | awk '{print $2, $3}')
  DELTA=$(python3 -c "o=int('$OFF',16); po,pv='$V'.split(); print(hex(o+int(pv,16)-int(po,16))[2:])")
  python3 scripts/minions/lattice537/nnue/fpcg.py $BIN $SP/t7_cg.txt $L $DELTA > $O/tput7_memo$memo.prof 2>&1
  kr=$(grep "known_realizable" $O/tput7_memo$memo.prof | head -1 | awk '{print $1}')
  echo "$(date +%H:%M) tput7 memo=$memo: $(grep 'self-play totals' $log | cut -c1-100) | $(grep 'fast-realizer memo' $log) | known_realizable incl $kr | $(head -1 $O/tput7_memo$memo.prof)" >> $R
  rm -rf $SP/lg_t7
  sleep 30
done
echo "$(date +%H:%M) tput7 done" >> $R
