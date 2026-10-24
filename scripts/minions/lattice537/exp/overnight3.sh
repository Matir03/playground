#!/bin/bash
# The rest of the match queue with whole matches in one chunk (CHUNK_PAIRS=16: 32 games at once; the 4-pair
# chunks left the GPU ~1 GB / ~1.2 cores busy). Waits for the running bpmaxrep match and records its result.
cd /home/matir/playground
D=data/models/minions/lattice537; E=$D/exp; Q=$D/deep/queue
while ps -eo args | grep -q "^python3 .*chunked_match.py"; do sleep 20; done
grep -q "^bpmaxrep:" $Q/results.txt || echo "bpmaxrep: $(grep '^A score' $Q/bpmaxrep.log) ($(date +%T))" >> $Q/results.txt
CHUNK_PAIRS=16 bash $Q/run.sh
echo "$(date +%T) queue (chunk 16) done" >> $E/overnight.status
