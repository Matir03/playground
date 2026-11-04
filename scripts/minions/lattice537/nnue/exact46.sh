#!/bin/bash
# exact46: plan hand-offs by atomic outcome (what skipping the atomic search after plan-unknown would cost), filtered generator on.
# resolve_witness 16%): outcomes, plan-space vs atomic, call sites, and how many queries REPEAT (STEPS_EXACT_DUP=1) --
# decides between a cross-lattice exact cache (incl. impossible results) and a faster search. New cycle config, 180 s.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.hand
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
rm -rf $SP/lg_e46; log=$O/exact46.log
timeout 600 $BIN lattice-gen --out $SP/lg_e46 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
  --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 16 --ramp-secs 60 \
  --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
echo "$(date +%H:%M) exact46: $(grep 'exact search:' $log | sed 's/^ *//') | $(grep 'exact search nodes' $log | sed 's/^ *//') | $(grep 'exact dfs by budget' $log | sed 's/^ *//') | $(grep 'plan hand-offs' $log | sed 's/^ *//') | $(grep 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*')" >> $R
rm -rf $SP/lg_e46
echo "$(date +%H:%M) exact46 done" >> $R
