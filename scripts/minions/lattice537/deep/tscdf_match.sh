#!/bin/bash
# CDF Thompson sampling (tscdf: widening + selection from the --cdf head) vs the current search, gen 1356 both seats, after the backup matches.
cd /home/matir/playground
D=data/models/minions/lattice537
O=$D/deep/backup_match
source scripts/ort-env.sh > /dev/null 2>&1
NET=$D/nets/gen1356
while ps -p 36851 > /dev/null 2>&1; do sleep 30; done
echo "tscdf start $(date +%T)" >> $O/status
python3 $D/chunked_match.py ./target-ts/release/minions-engine steps-match --a "pw=16/0.5:tscdf:vprior=100:$NET" --b "pw=16/0.5:vprior=100:$NET" \
  --pairs 16 --n1 800 --threads 24 --seed 4242 --opening-turns 2 --even-bid --game-log $O/tscdf.jsonl > $O/tscdf.log 2>&1
echo "tscdf: $(grep '^A score' $O/tscdf.log) ($(date +%T))" >> $O/status
