#!/bin/bash
cd /home/matir/playground
D=data/models/minions/lattice537; E=$D/exp; Q=$D/deep/queue
echo "$(date +%T) round 4 (t2b replications) start" >> $E/overnight.status
CHUNK_PAIRS=16 bash $Q/run2.sh
echo "$(date +%T) round 4 done" >> $E/overnight.status
