#!/bin/bash
# --keep-tree as a pure speed-up for the control recipe (2026-10-27, user: drop large trees; keep the old chain
# strategy, add caching for speed only). ABBA 300 s lattice-gen runs on gen1365 with the control chain's flags
# (chainexp/extend.sh), plain vs --keep-tree; the status line reports turns searched on kept trees and visits inherited.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/ktest; BIN=$O/minions-engine; R=$O/results.txt
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
T2_RECORDS="--target-t1 9000 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000"
run() {  # run <name> <extra>
  rm -rf "${O:?}/$1"; cp $D/openings.bin $O/$1.pool.bin
  $BIN lattice-gen --out $O/$1 --onnx $D/nets/gen1365 --secs 300 --start-turn-mean 10 --seed 4711 --pool $O/$1.pool.bin --n1 800 --n2 20 \
    $T2_RECORDS --lview --value-prior-tau 100 $GEN_FLAGS $2 > $O/$1.log 2>&1
  echo "$(date +%H:%M) $1 exit $?: $(grep -E '^ *[0-9]+s: games' $O/$1.log | tail -1)" >> $R
  python/.venv/bin/python scripts/minions/lattice537/xchain/t2stats.py $O/$1 2>/dev/null | grep -v Warn >> $R
}
WATCH="ktest.sh" scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
run A1 ""; run B1 "--keep-tree"; run B2 "--keep-tree"; run A2 ""
echo "$(date +%H:%M) ktest done" >> $R
