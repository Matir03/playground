#!/bin/bash
# One-off: stop the cycle at the next generation boundary (STOP), wait for
# the main loop ($1) to exit, then restart it with the current start_cycle.sh.
cd /home/matir/playground
D=data/models/minions/lattice537
touch $D/STOP
while [ -d /proc/$1 ]; do sleep 20; done
rm -f $D/STOP
echo "- $(date +%H:%M) cycle restarted (rooted-per-t1 2)" >> $D/overnight.md
exec bash $D/start_cycle.sh
