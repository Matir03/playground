#!/bin/bash
# Restart the cycle once the widening sweep (pw_sweep/opt2d.py) logs "done"
# (2026-10-13: the cycle is paused for the sweep, user's call).
cd /home/matir/playground
D=data/models/minions/lattice537
until grep -q "opt2d done" $D/pw_sweep/results.txt; do sleep 300; done
while ps -eo args | grep -q "^python3 .*pw_sweep/opt2d.py$"; do sleep 30; done
source scripts/ort-env.sh
rm -f $D/STOP
echo "- $(date +%H:%M) sweep done: cycle restarted by resume_after_sweep.sh" >> $D/overnight.md
GEN_SECS=800 LR=3e-4 EPOCHS=0.5 SP_CHAMP=1 MIN_WINDOW=2 T2M_ONLY=1 LEARN_FLAGS="--lview --t1-node --energy-weight 0.2 --t2-sub t2m" T2_RECORDS="--rooted-frac 0.5 --rooted-secs 380 --rooted-mean-too" OPEN_FLAGS="--start-turn-max 30 --even-open-tau 0.02 --even-open-tol 0.1 --random-handicap" T1_ARCH=pos:96x8 T2_ARCH=96x6 RESET_MIN=0 GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 4 --game-log" exec bash $D/cycle.sh >> $D/cycle.log 2>&1 < /dev/null
