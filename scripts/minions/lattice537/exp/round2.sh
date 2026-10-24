#!/bin/bash
# Round 2 (2026-10-24 ~04:00): data under MAX tier-1 backup (x3, x4), then variants on gens 1357-1363 + x1..x4
# with equal steps (t2: 11 x 18k = 198k; with t2b + 4 x 110k = 638k), then matches with max backup in both seats.
# E2: tier 1 reads the lview POSITION value (trained on tier-1 targets only; no --t1-node), so the back-filled
# root targets train only the node value. (Round 1's --t1-trunk head was under-trained: Spearman 0.56 vs 0.68.)
cd /home/matir/playground
D=data/models/minions/lattice537; E=$D/exp; Q=$D/deep/queue
log() { echo "$(date +%T) $*" >> $E/overnight.status; }
while pgrep -x overnight3.sh > /dev/null; do sleep 30; done
log "round 2 start"
BP=inf bash $E/gen.sh 3 4; log "x3 x4: $(tail -1 $E/gen.status)"
export T2B_RATIO="198 / 638"
bash $E/train.sh A2_base; log "A2 trained"
bash $E/train.sh B2_t2b --t2-sub t2,t2b; log "B2 trained"
T1NODE= bash $E/train.sh E2_t2b_posval --t2-sub t2,t2b; log "E2 trained"
S=pw=16/0.5:t1x=bp=inf:vprior=100:$E/nets; T=./target-ts/release/minions-engine
cat >> $Q/queue.txt <<EOQ
r2_t2b $T 16 4040 $S/B2_t2b $S/A2_base
r2_t2b_posval $T 16 4040 $S/E2_t2b_posval $S/A2_base
r2_A2_vs_gen1362 $T 16 4041 $S/A2_base pw=16/0.5:t1x=bp=inf:vprior=100:$D/nets/gen1362
EOQ
CHUNK_PAIRS=16 bash $Q/run.sh; log "round 2 queue done"
