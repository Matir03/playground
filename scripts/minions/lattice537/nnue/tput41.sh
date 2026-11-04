#!/bin/bash
# tput41: exact-search budget in-process (LATTICE_FLIP_WHAT=xbudget, arm 1 = STEPS_EXACT_BUDGET2 vs the user's 1000):
# exact39 -- 3.43M of 6.69M queries end out of budget (44% of exact time) and are treated as dead anyway. THROUGHPUT only:
# a smaller budget changes which options count as legal (strength = separate test, user's call). 300 s, 10 s arms.
cd /home/matir/playground
sleep 2
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.xb
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for v in "xb300|xbudget|1|0|STEPS_EXACT_BUDGET2=300" "xb500|xbudget|1|0|STEPS_EXACT_BUDGET2=500"; do
  IFS='|' read -r tag what pipe prow extra <<< "$v"
  i=$((i + 1)); rm -rf $SP/lg_t41; log=$O/tput41_${i}_$tag.log
  LATTICE_FLIP_SECS=10 LATTICE_FLIP_WHAT=$what LATTICE_PIPE=$pipe LATTICE_PIPE_ROWS=$prow env $extra timeout 900 $BIN lattice-gen \
    --out $SP/lg_t41 --onnx $G --secs 300 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput41 run $i $tag (flip $what): $(grep 'flip arms' $log | sed 's/^ *//') | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep 'exact search nodes' $log | sed 's/^ *//') | $(grep 'exact search:' $log | sed 's/^ *//' | cut -c1-110) | $(grep -a '^runner:' $log | tail -1 | grep -o 'pipe fires.*')" >> $R
  rm -rf $SP/lg_t41
  sleep 30
done
echo "$(date +%H:%M) tput41 done" >> $R
