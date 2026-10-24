#!/bin/bash
# User (2026-10-13): once the widening sweep is done, self-play and the
# gates use its optimum. Waits for the 800-visit run (self-play and gates
# search 800 tier-1 visits), writes cycle_pw, stops the cycle at the next
# generation boundary and restarts it through start_cycle.sh.
cd /home/matir/playground
D=data/models/minions/lattice537
until grep -q "opt2d done n 800" $D/pw_sweep/results.txt; do sleep 300; done
read C A < <(python3 -c "
import json; r = json.load(open('$D/pw_sweep/opt2d_800.json'))['runs']['800']['best']
print(f'{2 ** r[0] / 800 ** r[1]:.4g} {r[1]:.3g}')")
echo "PW_C=$C PW_ALPHA=$A" > $D/cycle_pw
echo "- $(date +%H:%M) sweep (800) done: optimum c $C alpha $A; stopping the cycle to apply it" >> $D/overnight.md
touch $D/STOP
while ps -eo args | grep -q "^bash data/models/minions/lattice537/cycle.sh"; do sleep 30; done
rm -f $D/STOP
echo "- $(date +%H:%M) cycle restarted with c $C alpha $A (self-play GEN_FLAGS + gate PW_SPEC)" >> $D/overnight.md
exec bash $D/start_cycle.sh
