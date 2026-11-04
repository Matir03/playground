#!/bin/bash
# soak64: dp + arena + 24 games per process (the throughput settings found 2026-11-04) -- 2 x 900 s lattice-gen, counting
# panics / errors and memory, before recommending them for the cycle.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.arena
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
for i in 1 2; do
  rm -rf $SP/lg_s64; log=$O/soak64_$i.log
  STEPS_DP_REALIZE=1 timeout 1500 $BIN lattice-gen --out $SP/lg_s64 --onnx $G --secs 900 --start-turn-mean 10 --seed $((4242 + i)) --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; mem=999; while kill -0 $pid 2> /dev/null; do a=$(free -g | awk '/Mem/ {print $7}'); [ "$a" -lt "$mem" ] && mem=$a; sleep 20; done; wait $pid
  echo "$(date +%H:%M) soak64 run $i (dp, arena, 24 games, 900 s): exit $? | min avail ${mem}G | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | games $(grep -o 'games [0-9]*' $log | tail -1) | panics $(grep -c -i panick $log) errors $(grep -c '^Error' $log)" >> $R
  rm -rf $SP/lg_s64
done
echo "$(date +%H:%M) soak64 done" >> $R
