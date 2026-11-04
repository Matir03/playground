#!/bin/bash
# tput36 (relaunched 04:13): in-flight per game, in-process. A 10 s flip is BIASED for in-flight (the bigger arm's extra
# visits finish in the next arm and get credited there: if32 read 0.954), so 60 s arms over 600 s (skip 60) here,
# bias ~ visit latency / 60 s. Arms vs the cycle's 16: 32, 24.
cd /home/matir/playground
sleep 5
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.flip3
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for v in "if32|inflight|1|0|LATTICE_INFLIGHT2=32" "if24|inflight|1|0|LATTICE_INFLIGHT2=24"; do
  IFS='|' read -r tag what pipe prow extra <<< "$v"
  i=$((i + 1)); rm -rf $SP/lg_t36; log=$O/tput36_${i}_$tag.log
  LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=$what LATTICE_PIPE=$pipe LATTICE_PIPE_ROWS=$prow env $extra timeout 1500 $BIN lattice-gen \
    --out $SP/lg_t36 --onnx $G --secs 600 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput36 run $i $tag (flip $what): $(grep 'flip arms' $log | sed 's/^ *//') | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep 'necro_kill memo' $log | sed 's/^ *//') | $(grep -a '^runner:' $log | tail -1 | grep -o 'pipe fires.*')" >> $R
  rm -rf $SP/lg_t36
  sleep 30
done
echo "$(date +%H:%M) tput36 done" >> $R
