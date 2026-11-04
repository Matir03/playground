#!/bin/bash
# tput37: in-flight per game in-process with 60 s arms, 660 s runs (600 s counted = 5 periods per arm; tput37's 600 s
# gave arm 1 five periods to arm 0's four, so its raw 1.24 for if24 was ~0.99 per second). lview NO_MOVE panic fixed.
# Arms vs the cycle's 16: 32, 24. Read the per-second ratio.
cd /home/matir/playground
sleep 5
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.flip4
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for v in "if32|inflight|1|0|LATTICE_INFLIGHT2=32" "if24|inflight|1|0|LATTICE_INFLIGHT2=24"; do
  IFS='|' read -r tag what pipe prow extra <<< "$v"
  i=$((i + 1)); rm -rf $SP/lg_t37; log=$O/tput37_${i}_$tag.log
  LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=$what LATTICE_PIPE=$pipe LATTICE_PIPE_ROWS=$prow env $extra timeout 1500 $BIN lattice-gen \
    --out $SP/lg_t37 --onnx $G --secs 660 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput37 run $i $tag (flip $what): $(grep 'flip arms' $log | sed 's/^ *//') | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep 'necro_kill memo' $log | sed 's/^ *//') | $(grep -a '^runner:' $log | tail -1 | grep -o 'pipe fires.*')" >> $R
  rm -rf $SP/lg_t37
  sleep 30
done
echo "$(date +%H:%M) tput37 done" >> $R
