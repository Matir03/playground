#!/bin/bash
# restart_boundary <reason>: at the next generation boundary stop the board10 cycle and start it again (so it picks up
# start_cycle.sh's current exports). 2026-11-13: EVAL_GREEDY=1 (user: evals also against greedy).
cd /home/matir/playground
D=data/models/minions/board10
n0=$(grep -c "^=== stopped" $D/cycle.log)
touch $D/STOP
until [ "$(grep -c '^=== stopped' $D/cycle.log)" -gt "$n0" ]; do sleep 30; done
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 10; done
rm -f $D/STOP
echo "=== restart: $1 ($(date '+%m-%d %T'))" >> $D/cycle.log
echo "$(date '+%m-%d %T') [board10] restart at the gen boundary: $1" >> data/models/minions/lattice537/overnight.md
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
