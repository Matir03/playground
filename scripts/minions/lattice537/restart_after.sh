#!/bin/bash
# One-off (2026-10-14 21:2x): the main loop exits after gen 961 because
# gen 960's training failed (fixed by hand); restart it then.
cd /home/matir/playground
D=data/models/minions/lattice537
while [ -d /proc/$1 ]; do sleep 20; done
rm -f $D/STOP
echo "  gen 960 trained by hand (expandable segments, 0.7 cap); cycle restarted ($(date +%T))" >> $D/cycle.log
exec bash $D/start_cycle.sh
