#!/bin/bash
# curr10 (user 2026-11-13 11:25): "the opening depth can be kept at median 10, as long as there's non-trivial mass at 0".
# At the next generation boundary: stop the cycle, install the binary with lattice-gen --open-turns-zero-frac
# (bin/minions-engine.zero-staged; old kept as bin/minions-engine.pre-zero) and cycle.sh.new / start_cycle.sh.new
# (OPEN_MIN 10 = the curriculum ends at depth 10; OPEN_ZERO 0.1 = 10% of games from the start position; the pool is
# rebuilt since its flags change; evals start 3 gens after the curriculum's end), restart.
cd /home/matir/playground
D=data/models/minions/board10
S=scripts/minions/board10
n0=$(grep -c "^=== stopped" $D/cycle.log)
touch $D/STOP
until [ "$(grep -c '^=== stopped' $D/cycle.log)" -gt "$n0" ]; do sleep 30; done
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 10; done
cp $D/bin/minions-engine $D/bin/minions-engine.pre-zero
cp $D/bin/minions-engine.zero-staged $D/bin/minions-engine.tmp && mv $D/bin/minions-engine.tmp $D/bin/minions-engine
mv $S/cycle.sh.new $S/cycle.sh
mv $S/start_cycle.sh.new $S/start_cycle.sh
chmod +x $S/cycle.sh $S/start_cycle.sh
rm -f $D/STOP
echo "=== curr10: opening depth held at median 10 (curriculum end), 10% of games from the start position; binary $(git rev-parse --short HEAD) ($(date '+%m-%d %T'))" >> $D/cycle.log
echo "$(date '+%m-%d %T') [board10] opening depth held at median 10 + 10% of games from the start position (user); curriculum ends there, self-play evals from 3 gens later; old binary bin/minions-engine.pre-zero" >> data/models/minions/lattice537/overnight.md
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
