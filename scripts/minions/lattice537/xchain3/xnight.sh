#!/bin/bash
# Overnight large-tree variants (2026-10-27, user: try harvest-min 800 vs 400 and the tier-2 prior variants), 8 rounds
# each with xchain3's checks (a chain that fails a check stops itself):
#   V1 vp400   value prior tau 0.02, harvest-min 400
#   V4 vp800r  regular-size trees: 800 visits per base move, harvest-min 800 and energy 800 (user: like normal self-play with the cache)
#   V2 vp800   value prior tau 0.02, harvest-min 800
#   V3 tp<x>   trained prior: the best of pscreen's P1 (visits^1/3) / P2 (softmax q) / P4 (raw) by match score,
#              harvest-min of the better of V1/V2 (by their last check)
cd /home/matir/playground
while pgrep -x pick2.sh > /dev/null || pgrep -x pscreen.sh > /dev/null || pgrep -x phase.sh > /dev/null; do sleep 30; done
D=data/models/minions/lattice537; S=scripts/minions/lattice537
R=$D/xchain3/night.txt; mkdir -p $D/xchain3
log() { echo "$(date +%H:%M) $*" >> $R; }
NAME=vp400 TAU=0.02 HMIN=400 $S/xchain3/xchain3.sh; log "vp400 exit $?: $(tail -1 $D/xchain3/vp400/results.txt)"
NAME=vp800r N1=800 EMIN=800 TAU=0.02 HMIN=800 $S/xchain3/xchain3.sh; log "vp800r exit $?: $(tail -1 $D/xchain3/vp800r/results.txt)"
NAME=vp800 TAU=0.02 HMIN=800 $S/xchain3/xchain3.sh; log "vp800 exit $?: $(tail -1 $D/xchain3/vp800/results.txt)"
last() { grep -oP 'match chk_X[0-9]+_vs_1365: A score \K[0-9.]+' $D/xchain3/$1/results.txt | tail -1; }
H=$(python3 -c "print(800 if float('$(last vp800)' or 0) > float('$(last vp400)' or 0) else 400)")
best=$(python3 - $D/xchain2/pscreen/results.txt <<'PY'
import re, sys
sc = {}
for l in open(sys.argv[1]):
    m = re.search(r"match (P[124]) vs gen1365: A score ([0-9.]+)", l)
    if m: sc[m.group(1)] = float(m.group(2))
print(max(sc, key=sc.get) if sc else "P1")
PY
)
case $best in P1) PF="--t2h-prior-temp 3";; P2) PF="--t2h-prior-q 0.03 --min-prior-share 0.03";; *) PF="";; esac
log "V3: trained prior $best ($PF), harvest-min $H"
NAME=tp$best TAU=0 PRIORF="$PF" HMIN=$H $S/xchain3/xchain3.sh; log "tp$best exit $?: $(tail -1 $D/xchain3/tp$best/results.txt)"
log "xnight done"
