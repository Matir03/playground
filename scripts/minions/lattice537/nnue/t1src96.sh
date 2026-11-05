#!/bin/bash
# t1src96: where do tier-1 rows come from (values vs trunks for trunk-less expansions)? 120 s production run (si on, 24 games).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
rm -rf $SP/lg_s96; log=$O/t1src96.log
LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.t1src lattice-gen --out $SP/lg_s96 --onnx $G --secs 120 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
  --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 30 \
  --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
echo "$(date +%H:%M) t1src96: $(grep -a 'tier-1 rows by source' $log | sed 's/^ *//') | $(grep -a '^runner:' $log | tail -1 | grep -o 'CUDA graphs: tier 1 [0-9]* replays + [0-9]* plain, tier 2 [0-9]*')" >> $R
rm -rf $SP/lg_s96
