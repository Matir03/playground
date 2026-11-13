#!/bin/bash
# curr30 (user 2026-11-13 09:40): "back to 30-turn games instead of 22" and "start self evaluation after a few gens of the
# full curriculum". At the next generation boundary: stop the cycle, install cycle.sh.new / start_cycle.sh.new
# (FULL_GAMES=1: no turns-left relabel, games run from the opening's real depth to the real cap; the curriculum moves the
# depth median only, to OPEN_MIN 4; self-play evals gen g vs g-6 from 3 gens after the final medians, every 6 gens),
# restart. Same binary; the pool is rebuilt (its flags change).
cd /home/matir/playground
D=data/models/minions/board10
S=scripts/minions/board10
n0=$(grep -c "^=== stopped" $D/cycle.log)
touch $D/STOP
until [ "$(grep -c '^=== stopped' $D/cycle.log)" -gt "$n0" ]; do sleep 30; done
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 10; done
mv $S/cycle.sh.new $S/cycle.sh
mv $S/start_cycle.sh.new $S/start_cycle.sh
chmod +x $S/cycle.sh $S/start_cycle.sh
rm -f $D/STOP
echo "=== curr30: real 30-turn games (no turns-left relabel), curriculum on depth only (now $(cut -d' ' -f1 $D/curriculum) -> 4); self-play evals from 3 gens after the final depth ($(date '+%m-%d %T'))" >> $D/cycle.log
echo "$(date '+%m-%d %T') [board10] back to real 30-turn games (user): no turns-left relabel, curriculum moves depth only (to 4); self-play evals (g vs g-6) from 3 gens after the final depth, every 6 gens" >> data/models/minions/lattice537/overnight.md
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
