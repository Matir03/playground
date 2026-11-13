#!/bin/bash
# open16 (user 2026-11-12): training positions 16 turns deep with 6 turns left (was: from the end, median 5 turns before
# the cap = crowded turn-25 boards). At the next generation boundary: stop the cycle, install the binary with
# lattice-gen --open-turns / --turns-left (staged as bin/minions-engine.open16-staged; old one kept as
# bin/minions-engine.pre-open16), switch start_cycle.sh's openings (pool refills and inline openings) to
# --open-turns 16 --turns-left 6, drop the old opening pool (it refills on restart), restart. STEPS_INC stays off.
cd /home/matir/playground
D=data/models/minions/board10
S=scripts/minions/board10/start_cycle.sh
n0=$(grep -c "^=== stopped" $D/cycle.log)
touch $D/STOP
until [ "$(grep -c '^=== stopped' $D/cycle.log)" -gt "$n0" ]; do sleep 30; done
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 10; done
cp $D/bin/minions-engine $D/bin/minions-engine.pre-open16
cp $D/bin/minions-engine.open16-staged $D/bin/minions-engine.tmp && mv $D/bin/minions-engine.tmp $D/bin/minions-engine
sed -i 's/--from-end-median ${FROM_END:-5} /--open-turns ${OPEN_TURNS:-16} --turns-left ${TURNS_LEFT:-6} /' $S
grep -q -- '--turns-left ${TURNS_LEFT:-6} --ramp-secs' $S || \
  sed -i 's/--rooted-inflight ${RINFLIGHT:-16} --ramp-secs/--rooted-inflight ${RINFLIGHT:-16} --open-turns ${OPEN_TURNS:-16} --turns-left ${TURNS_LEFT:-6} --ramp-secs/' $S
mv $D/openings.bin $D/openings.pre-open16.bin 2>/dev/null
rm -f $D/STOP
echo "=== open16: openings 16 turns deep with 6 left; binary $(git rev-parse --short HEAD) ($(date '+%m-%d %T'))" >> $D/cycle.log
echo "$(date '+%m-%d %T') [board10] openings switched to 16 turns deep, 6 left (user); old pool openings.pre-open16.bin, old binary bin/minions-engine.pre-open16" >> data/models/minions/lattice537/overnight.md
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
