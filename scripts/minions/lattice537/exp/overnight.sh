#!/bin/bash
# Sequential overnight plan (2026-10-24 01:00): one GPU job at a time (lattice-gen is ~20 GB RSS).
cd /home/matir/playground
D=data/models/minions/lattice537; E=$D/exp
log() { echo "$(date +%T) $*" >> $E/overnight.status; }
while ps -eo args | grep -q "^/bin/bash $E/gen.sh\|^/bin/bash data/models/minions/lattice537/exp/gen.sh"; do sleep 30; done
log "x1 done: $(cat $E/gen.status | tail -1)"
rm -f $E/STOP
bash $E/gen.sh 2 2; log "x2: $(tail -1 $E/gen.status)"
bash $E/train.sh A_base; log "A trained"
bash $E/train.sh B_t2b --t2-sub t2,t2b; log "B trained"
bash $E/train.sh C_t2b_trunk --t2-sub t2,t2b --t1-trunk; log "C trained"
bash $D/deep/queue/run.sh; log "queue done"
