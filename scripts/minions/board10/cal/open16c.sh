#!/bin/bash
# open16c (user 2026-11-12, after open16b): opening depth centred on 16 -- D = 16 +- G, G geometric with median
# OPEN_SPREAD 3 (redrawn outside 1..28: median 16, 10-90% 10..22) -- instead of a plain geometric (median 11, mode 1);
# turns left still geometric (median 6), counter MAX_TURNS - L. At the next generation boundary: stop the cycle, install
# bin/minions-engine.open16c-staged (old one kept as bin/minions-engine.pre-open16c), add --open-turns-spread to
# start_cycle.sh's openings (pool refills and inline openings), drop the pool (it refills on restart), restart.
cd /home/matir/playground
D=data/models/minions/board10
S=scripts/minions/board10/start_cycle.sh
n0=$(grep -c "^=== stopped" $D/cycle.log)
touch $D/STOP
until [ "$(grep -c '^=== stopped' $D/cycle.log)" -gt "$n0" ]; do sleep 30; done
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 10; done
cp $D/bin/minions-engine $D/bin/minions-engine.pre-open16c
cp $D/bin/minions-engine.open16c-staged $D/bin/minions-engine.tmp && mv $D/bin/minions-engine.tmp $D/bin/minions-engine
grep -qF -- '--open-turns-spread' $S || \
  sed -i 's/--open-turns-median ${OPEN_MEDIAN:-16} /--open-turns-median ${OPEN_MEDIAN:-16} --open-turns-spread ${OPEN_SPREAD:-3} /g' $S
mv $D/openings.bin $D/openings.pre-open16c.bin 2>/dev/null
rm -f $D/STOP
echo "=== open16c: opening depth 16 +- geometric (median 3), turns left geometric (median 6); binary $(git rev-parse --short HEAD) ($(date '+%m-%d %T'))" >> $D/cycle.log
echo "$(date '+%m-%d %T') [board10] opening depth centred on 16 (16 +- geometric median 3, user); turns left geometric median 6; old binary bin/minions-engine.pre-open16c" >> data/models/minions/lattice537/overnight.md
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
