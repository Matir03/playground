#!/bin/bash
# In-process A/Bs (2026-11-04): cross-run drift is ~10% and hump-shaped, so arms alternate every 10 s inside ONE
# lattice-gen (LATTICE_FLIP_SECS=10, first 60 s skipped) and new t1 turns are counted per arm. New cycle config
# (rp0.25, in-flight 16, 3 sessions, no walks), 300 s each. Runs: A/A control; pipe 256 / 128 / adaptive vs the
# default runner; necro_kill memo on vs off.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.flip
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for v in "aa|none|0|0|1" "pipe256|pipe|1|256|1" "nk|nk|0|0|1" "pipe128|pipe|1|128|1" "pipeA|pipe|1|0|1" "aa2|none|0|0|1"; do
  IFS='|' read -r tag what pipe prow nk <<< "$v"
  i=$((i + 1)); rm -rf $SP/lg_t34; log=$O/tput34_${i}_$tag.log
  LATTICE_FLIP_SECS=10 LATTICE_FLIP_WHAT=$what LATTICE_PIPE=$pipe LATTICE_PIPE_ROWS=$prow LATTICE_NK_MEMO=$nk timeout 900 $BIN lattice-gen \
    --out $SP/lg_t34 --onnx $G --secs 300 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput34 run $i $tag (flip $what): $(grep 'flip arms' $log | sed 's/^ *//') | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep 'necro_kill memo' $log | sed 's/^ *//') | $(grep -a '^runner:' $log | tail -1 | grep -o 'pipe fires.*')" >> $R
  rm -rf $SP/lg_t34
  sleep 30
done
echo "$(date +%H:%M) tput34 done" >> $R
