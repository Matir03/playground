#!/bin/bash
# Restart the cycle with --lazy-witness at the gen 35 -> 36 boundary.
cd /home/matir/playground
L=data/models/minions/steps/cycle.log
until sed -n '/restart 13:45:22/,$p' $L | grep -q "gen 36: selfplay"; do sleep 5; done
for p in $(ps -eo pid,args | awk '/steps\/cycle.sh/ && !/awk/{print $1}'); do kill $p; done
sleep 1
for p in $(ps -eo pid,args | awk '/minions-engine steps-selfplay/ && !/awk/{print $1}'); do kill $p; done
sleep 3
rm -rf data/models/minions/steps/data/gen36
echo "=== restart $(date +%T): lazy witnesses; exact budget 5000 + Hall bound + free transpositions (from gen 35)" >> $L
START=36 EPOCHS=0.3 LEARN_FLAGS="--ema 0.999" exec data/models/minions/steps/run_cycle.sh >> $L 2>&1
