#!/bin/bash
# Large-tree variants, continued (2026-10-27): after the running t2like chain, t2like-d (user: why so few spawns? --
# counting distinct turns below a node gave spawn-stage nodes a median of 1 turn, so t2like records were 88% fates;
# t2like-d counts tier-2 descents (sink returns), as tier 2's own records do, plus every exhausted node (user: a widening
# that exhausts all children should always count)), then the value-prior chains.
cd /home/matir/playground
while pgrep -x xchain3.sh > /dev/null; do sleep 30; done
D=data/models/minions/lattice537; S=scripts/minions/lattice537
R=$D/xchain3/night.txt
log() { echo "$(date +%H:%M) $*" >> $R; }
log "t2like finished: $(tail -1 $D/xchain3/t2like/results.txt)"
NAME=t2liked TAU=0 FREEZEBN=0 ARM=K GENH="--harvest-min 400 --harvest-t2like --harvest-t2desc --harvest-exhausted" $S/xchain3/xchain3.sh; log "t2liked exit $?: $(tail -1 $D/xchain3/t2liked/results.txt)"
NAME=vp400 TAU=0.02 HMIN=400 $S/xchain3/xchain3.sh; log "vp400 exit $?: $(tail -1 $D/xchain3/vp400/results.txt)"
NAME=vp800r N1=800 EMIN=800 TAU=0.02 HMIN=800 $S/xchain3/xchain3.sh; log "vp800r exit $?: $(tail -1 $D/xchain3/vp800r/results.txt)"
NAME=vp800 TAU=0.02 HMIN=800 $S/xchain3/xchain3.sh; log "vp800 exit $?: $(tail -1 $D/xchain3/vp800/results.txt)"
log "xnight2 done"
