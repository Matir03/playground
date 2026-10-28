#!/bin/bash
# Large-tree variants (2026-10-27, user), 8 rounds. FIRST t2like: tier-2 records built as tier 2's own from the large
# trees (min 400 widenings, max initial values, one count per turn), control recipe -- large trees should do at least
# as well with the same targets. Then
# each with xchain3's checks (a chain that fails a check stops itself):
#   V1 vp400   value prior tau 0.02, harvest-min 400
#   V4 vp800r  regular-size trees: 800 visits per base move, harvest-min 800 and energy 800 (user: like normal self-play with the cache)
#   V2 vp800   value prior tau 0.02, harvest-min 800
cd /home/matir/playground
while pgrep -x pick2.sh > /dev/null || pgrep -x pscreen.sh > /dev/null || pgrep -x phase.sh > /dev/null || pgrep -x fopen.sh > /dev/null; do sleep 30; done
D=data/models/minions/lattice537; S=scripts/minions/lattice537
R=$D/xchain3/night.txt; mkdir -p $D/xchain3
log() { echo "$(date +%H:%M) $*" >> $R; }
NAME=t2like TAU=0 FREEZEBN=0 ARM=K GENH="--harvest-min 400 --harvest-t2like" $S/xchain3/xchain3.sh; log "t2like exit $?: $(tail -1 $D/xchain3/t2like/results.txt)"
NAME=vp400 TAU=0.02 HMIN=400 $S/xchain3/xchain3.sh; log "vp400 exit $?: $(tail -1 $D/xchain3/vp400/results.txt)"
NAME=vp800r N1=800 EMIN=800 TAU=0.02 HMIN=800 $S/xchain3/xchain3.sh; log "vp800r exit $?: $(tail -1 $D/xchain3/vp800r/results.txt)"
NAME=vp800 TAU=0.02 HMIN=800 $S/xchain3/xchain3.sh; log "vp800 exit $?: $(tail -1 $D/xchain3/vp800/results.txt)"
# (V3, the trained-prior chain, dropped 2026-10-27: pscreen showed large-tree-only prior targets lose; t2like replaces it)
log "xnight done"
