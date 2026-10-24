#!/bin/bash
# Waits for the old sweep's last match (n 800 c 8 vs c 2), records it, then runs adaptive.py.
O=/home/matir/playground/data/models/minions/lattice537/pw_sweep
while ps -eo args | grep -q "[p]w_sweep/minions-engine steps-match --a pw=8/0.5"; do sleep 30; done
echo "$(date +%H:%M) n 800 c 8 vs c 2: $(grep '^A score' $O/n800_c8.log || tail -1 $O/n800_c8.log)" >> $O/results.txt
python3 $O/adaptive.py
