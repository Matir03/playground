#!/bin/bash
# After round 2's queue: max vs mean at 1600 tier-1 visits (robustness of the max-backup result).
cd /home/matir/playground
D=data/models/minions/lattice537; E=$D/exp; Q=$D/deep/queue
while pgrep -x round2.sh > /dev/null; do sleep 30; done
echo "$(date +%T) round 3 (n1 1600) start" >> $E/overnight.status
N1=1600 CHUNK_PAIRS=16 bash $Q/run2.sh
echo "$(date +%T) round 3 done" >> $E/overnight.status
