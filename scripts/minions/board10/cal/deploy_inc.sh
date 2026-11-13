#!/bin/bash
# deploy_inc (user 2026-11-13 02:05: "deploy the speedup"): at the next generation boundary stop the board10 cycle, add
# STEPS_INC=1 (incremental tier-2 option queries from a cached end-of-plan position, legal.rs, commit 5984c78; already in the
# running binary 0de5e14) to start_cycle.sh's exports, and restart. Generation times before/after are the production A/B.
cd /home/matir/playground
D=data/models/minions/board10
S=scripts/minions/board10/start_cycle.sh
n0=$(grep -c "^=== stopped" $D/cycle.log)
touch $D/STOP
until [ "$(grep -c '^=== stopped' $D/cycle.log)" -gt "$n0" ]; do sleep 30; done
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 10; done
grep -q "STEPS_INC=1" $S || sed -i 's/^export LATTICE_SPAWN_INHERIT=1 /export STEPS_INC=1 LATTICE_SPAWN_INHERIT=1 /' $S
rm -f $D/STOP
echo "=== deploy_inc: STEPS_INC=1 (incremental option queries), binary 0de5e14 ($(date '+%m-%d %T'))" >> $D/cycle.log
echo "$(date '+%m-%d %T') [board10] deployed incremental tier-2 option queries (STEPS_INC=1, user); same binary 0de5e14" >> data/models/minions/lattice537/overnight.md
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
