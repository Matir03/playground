#!/bin/bash
# tput57: the arena build (inline StepState cell lists, per-lattice node-list arena, inline DP stacks + reused
# failure sets) vs dp2 (same code before), both with STEPS_DP_REALIZE=1. First the CPU-only rooted bench ABBA x2
# (digests must match), then cross-run mirrored lattice-gen 180 s no-walk: base arena arena base base arena.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
for b in base arena arena base base arena arena base; do
  echo "$(date +%H:%M) tput57 rooted_bench $b: $(STEPS_DP_REALIZE=1 BENCH_N=128 timeout 900 $O/libtest.$b --ignored --nocapture rooted_bench 2>&1 | grep -o 'expansions in [0-9.]*s\|digest [0-9a-f]*' | tr '\n' ' ')" >> $R
done
i=0
for b in dp2 arena arena dp2 dp2 arena; do
  i=$((i + 1)); rm -rf $SP/lg_t57; log=$O/tput57_${i}_$b.log
  STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.$b lattice-gen --out $SP/lg_t57 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput57 run $i $b (dp on): $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | peak rss $(grep -o 'rss [0-9.]* *[GM]B' $log | tail -1) | $(grep -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_t57
  sleep 30
done
echo "$(date +%H:%M) tput57 done" >> $R
