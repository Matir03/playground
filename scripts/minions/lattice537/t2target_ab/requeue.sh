#!/bin/bash
# Once both nets are trained, restart run.py so its match uses 8 threads
# (memory: cycle + evals + widening sweep + this match must fit in 24 GB).
cd /home/matir/playground; X=data/models/minions/lattice537/t2target_ab
until [ -f $X/mean/meta.json ] && [ -f $X/max/meta.json ]; do sleep 5; done
for p in $(ps -eo pid,args | awk '/[t]2target_ab\/run.py/ {print $1}'); do kill $p; done
for p in $(ps -eo pid,args | awk '/[t]2target_ab\/minions-engine/ {print $1}'); do kill $p; done
sleep 2
setsid nohup python3 $X/run.py < /dev/null > $X/run.out 2>&1 &
