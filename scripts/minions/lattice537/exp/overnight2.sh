#!/bin/bash
# overnight.sh from the training step on (the first train.sh waited on the systemd tree server).
cd /home/matir/playground
D=data/models/minions/lattice537; E=$D/exp
log() { echo "$(date +%T) $*" >> $E/overnight.status; }
bash $E/train.sh A_base; log "A trained"
bash $E/train.sh B_t2b --t2-sub t2,t2b; log "B trained"
bash $E/train.sh C_t2b_trunk --t2-sub t2,t2b --t1-trunk; log "C trained"
bash $D/deep/queue/run.sh; log "queue done"
