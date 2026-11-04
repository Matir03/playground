#!/bin/bash
# exact39: where the exact witness search time goes (prof38: exact_realize 24.7%, plan_realize_scaled 18.8%, lazy
# resolve_witness 16%): outcomes, plan-space vs atomic, call sites, and how many queries REPEAT (STEPS_EXACT_DUP=1) --
# decides between a cross-lattice exact cache (incl. impossible results) and a faster search. New cycle config, 180 s.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.exst
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
rm -rf $SP/lg_e39; log=$O/exact39.log
STEPS_EXACT_DUP=1 timeout 600 $BIN lattice-gen --out $SP/lg_e39 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
  --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
  --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
echo "$(date +%H:%M) exact39: $(grep 'exact search:' $log | sed 's/^ *//') | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*')" >> $R
rm -rf $SP/lg_e39
echo "$(date +%H:%M) exact39 done" >> $R
