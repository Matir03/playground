#!/bin/bash
# unpaired (user 2026-11-13 16:00): no cash jitter; greedy matches keep both seat orders per position with the net's
# bid; net-vs-net matches give every game its own opening. At the next generation boundary (after gen 74's eval):
# stop the cycle, install bin/minions-engine.unpaired-staged (MATCH_NET_UNPAIRED; old kept as
# bin/minions-engine.pre-unpaired), restart (start_cycle.sh: MATCH_MONEY_JITTER 0, MATCH_NET_UNPAIRED 1).
cd /home/matir/playground
D=data/models/minions/board10
n0=$(grep -c "^=== stopped" $D/cycle.log)
touch $D/STOP
until [ "$(grep -c '^=== stopped' $D/cycle.log)" -gt "$n0" ]; do sleep 30; done
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 10; done
cp $D/bin/minions-engine $D/bin/minions-engine.pre-unpaired
cp $D/bin/minions-engine.unpaired-staged $D/bin/minions-engine.tmp && mv $D/bin/minions-engine.tmp $D/bin/minions-engine
rm -f $D/STOP
echo "=== unpaired: evals without cash jitter; net-vs-net games each on their own opening; binary $(git rev-parse --short HEAD) ($(date '+%m-%d %T'))" >> $D/cycle.log
echo "$(date '+%m-%d %T') [board10] evals: no cash jitter, net-vs-net games each on their own opening (greedy keeps seat pairs); old binary bin/minions-engine.pre-unpaired" >> data/models/minions/lattice537/overnight.md
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
