#!/bin/bash
# Tier-1 backup matches (gen 1356 both seats, 800 visits, 16 pairs each, paired seeds) after the 660 eval:
# A = power-mean backup variants, B = the current mean backup (pw16). Cycle stays paused.
cd /home/matir/playground
D=data/models/minions/lattice537
O=$D/deep/backup_match
source scripts/ort-env.sh > /dev/null 2>&1
NET=$D/nets/gen1356
B="pw=16/0.5:vprior=100:$NET"
while ps -p 31984 > /dev/null 2>&1; do sleep 30; done
for V in bp4:pw=16/0.5:t1x=bp=4 bp16:pw=16/0.5:t1x=bp=16 bp16pw4:pw=4/0.5:t1x=bp=16; do
  name=${V%%:*}; A="${V#*:}:vprior=100:$NET"
  echo "$name start $(date +%T)" >> $O/status
  python3 $D/chunked_match.py ./target-dev/release/minions-engine steps-match --a "$A" --b "$B" \
    --pairs 16 --n1 800 --threads 24 --seed 4242 --opening-turns 2 --even-bid --game-log $O/$name.jsonl > $O/$name.log 2>&1
  echo "$name: $(grep '^A score' $O/$name.log) ($(date +%T))" >> $O/status
done
