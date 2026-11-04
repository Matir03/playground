#!/bin/bash
# xdump45: exact-query corpus from production-shaped self-play (every 40th exact call incl. plan's nested verifies),
# then baseline steps-exact-bench timings + labels at budgets 25 / 1000 / 5000 (the dfs speed work must reproduce the
# labels byte for byte). The dfs is ~20% of self-play CPU (prof38).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.xbb
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
X=$O/xcorpus45; mkdir -p $X; rm -f $X/q.bin; rm -rf $SP/lg_x45
STEPS_EXACT_DUMP=$X/q.bin STEPS_EXACT_DUMP_EVERY=40 timeout 600 $BIN lattice-gen --out $SP/lg_x45 --onnx $G --secs 150 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
  --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
  --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $X/gen.log 2>&1
rm -rf $SP/lg_x45
echo "$(date +%H:%M) xdump45 corpus: $(ls -la $X/q.bin | awk '{print $5}') bytes" >> $R
for b in 25 1000 5000; do
  /usr/bin/time -f "%e s %M KB" $BIN steps-exact-bench --corpus $X/q.bin --budget $b --labels-out $X/labels_$b.bin > $X/bench_$b.log 2>&1
  echo "$(date +%H:%M) xdump45 bench budget $b: $(tail -4 $X/bench_$b.log | tr '\n' ' ' | cut -c1-400)" >> $R
done
echo "$(date +%H:%M) xdump45 done" >> $R
