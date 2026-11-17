#!/bin/bash
# Resume the variant chains after the NNUE matches (2026-10-30 21:15): qptake from round 2's checks, then qp.
cd /home/matir/playground
D=data/models/minions/lattice537; S=scripts/minions/lattice537; NR=$D/vchain/night.txt
QP="--quick --quick-visited-plain --reuse-p 0.5 --reuse-level 2"
NAME=qptake GENX="$QP --t2-take" $S/vchain/vchain.sh; echo "$(date +%H:%M) qptake exit $?: $(tail -1 $D/vchain/qptake/results.txt)" >> $NR
NAME=qp GENX="$QP" $S/vchain/vchain.sh; echo "$(date +%H:%M) qp exit $?: $(tail -1 $D/vchain/qp/results.txt)" >> $NR
echo "$(date +%H:%M) vresume done" >> $NR
