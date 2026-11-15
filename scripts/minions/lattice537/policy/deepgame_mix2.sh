#!/bin/bash
# Phase D of the deep-game pilot (user 2026-11-15): deep policy games and value games in ONE lattice-gen process
# (--deep-workers), so their GPU calls batch together; same flags as pilot phases A-C. Waits for deepgame_pilot.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/deepgame
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
B=$D/policy/minions-engine.mix2; NET=$D/nets/gen1356
SEARCH="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
while ps -eo args | grep -q "^/bin/bash scripts/minions/lattice537/policy/deepgame_pilot.sh|scripts/minions/board10/prof_t2.sh"; do sleep 20; done
cp $D/openings_std1.bin $O/pool_m2.bin; rm -rf $O/m2
echo "=== D2: mixed, one process, deep tier-1 not held ($(date +%T))"
$B lattice-gen --out $O/m2 --onnx $NET --secs ${SECS:-600} --start-turn-mean 10 --seed 91 --pool $O/pool_m2.bin --n1 800 --n2 20 \
  --rooted-frac 0 --lview --value-prior-tau 100 $GEN_FLAGS $SEARCH --deep-workers 5 --deep-games 1 --deep-n1 32000 --deep-backup-p 16 > $O/m2.log 2>&1
echo "done ($(date +%T))"
