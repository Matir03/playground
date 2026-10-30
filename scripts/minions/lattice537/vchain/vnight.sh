#!/bin/bash
# Variant self-play chains (2026-10-30), 8 rounds each vs chainexp's control c1..c8:
#   take    --t2-take (hard exclusion: repeats 66% -> 1%, ~20% faster self-play, neutral in matches)
#   qptake  qprp2 search + --t2-take (the candidate restart config)
#   qp      qprp2 search alone (the planned restart config)
cd /home/matir/playground
D=data/models/minions/lattice537; S=scripts/minions/lattice537; R=$D/vchain/night.txt
log() { echo "$(date +%H:%M) $*" >> $R; }
QP="--quick --quick-visited-plain --reuse-p 0.5 --reuse-level 2"
NAME=take GENX="--t2-take" $S/vchain/vchain.sh; log "take exit $?: $(tail -1 $D/vchain/take/results.txt)"
NAME=qptake GENX="$QP --t2-take" $S/vchain/vchain.sh; log "qptake exit $?: $(tail -1 $D/vchain/qptake/results.txt)"
NAME=qp GENX="$QP" $S/vchain/vchain.sh; log "qp exit $?: $(tail -1 $D/vchain/qp/results.txt)"
log "vnight done"
