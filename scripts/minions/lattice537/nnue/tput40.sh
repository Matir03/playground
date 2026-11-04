#!/bin/bash
# tput40: exact-query memo (STEPS_EXACT_MEMO; all outcomes incl. impossible / out-of-budget; exact39: 23% of 6.7M
# exact queries repeat, exact search ~25% of tier-2 CPU) in-process, 10 s arms, 300 s, x2; plus an A/A.
cd /home/matir/playground
sleep 2
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.xmemo
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for v in "xmemo|xmemo|1|0|X=1" "aa|none|1|0|X=1" "xmemo2|xmemo|1|0|X=1"; do
  IFS='|' read -r tag what pipe prow extra <<< "$v"
  i=$((i + 1)); rm -rf $SP/lg_t40; log=$O/tput40_${i}_$tag.log
  LATTICE_FLIP_SECS=10 LATTICE_FLIP_WHAT=$what LATTICE_PIPE=$pipe LATTICE_PIPE_ROWS=$prow env $extra timeout 900 $BIN lattice-gen \
    --out $SP/lg_t40 --onnx $G --secs 300 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput40 run $i $tag (flip $what): $(grep 'flip arms' $log | sed 's/^ *//') | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep 'exact memo' $log | sed 's/^ *//') | $(grep 'exact search:' $log | sed 's/^ *//' | cut -c1-110) | $(grep -a '^runner:' $log | tail -1 | grep -o 'pipe fires.*')" >> $R
  rm -rf $SP/lg_t40
  sleep 30
done
echo "$(date +%H:%M) tput40 done" >> $R
