#!/bin/bash
# t1cmp82: could the NNUE value new tier-1 turns (GPU tier 1 only for turns whose lattice gets built)? Measures the
# share of sink values whose turn later builds a lattice, and NNUE (m6e leaf stack) vs tier-1 value agreement. 180 s, 24 games, si on.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
rm -rf $SP/lg_c82; log=$O/t1cmp82.log
T1_CMP=1 LATTICE_NNUE=$O/m6e/n8.bin LATTICE_NNUE_STAGES=x LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.t1cmp lattice-gen --out $SP/lg_c82 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
  --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 \
  --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
echo "$(date +%H:%M) t1cmp82: $(grep -a 'tier-1 vs NNUE' $log | tail -1 | sed 's/^ *//') | $(grep -a 'values [0-9]*/s' $log | tail -2 | head -1 | grep -o 'values [0-9]*/s') | $(grep -a -c -i panick $log) panics" >> $R
rm -rf $SP/lg_c82
