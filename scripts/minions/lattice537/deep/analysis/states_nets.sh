#!/bin/bash
# Root-turn values of several nets on the deep trees (deep-states --net), for offline value-quality checks.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; A=$D/deep/analysis
for n in "$@"; do
  name=$(basename $n)
  [ -f $A/rs_$name.bin ] && continue
  /usr/bin/time -v ./target-ts2/release/minions-engine deep-states --run $D/deep/run32k --out $A/rs_$name.tmp --threads 6 --net $n > $A/rs_$name.log 2>&1 \
    && mv $A/rs_$name.tmp $A/rs_$name.bin
  echo "$name $(date +%T) $(grep -E 'Maximum resident|Elapsed' $A/rs_$name.log | tr -s ' ' | tr '\n' ' ')" >> $A/states_nets.status
done
