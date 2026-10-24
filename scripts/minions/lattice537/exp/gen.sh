#!/bin/bash
# Experimental data (2026-10-24 overnight): the cycle recipe with net gen1362, bp16 tier-1 backup and
# back-filled tier-2 records (t2b/). gen.sh <first> <last>; waits for no training process.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; E=$D/exp
BIN=./target-ts/release/minions-engine
NET=${NET:-$D/nets/gen1362}
for g in $(seq $1 $2); do
  [ -f $E/data/x$g/DONE ] && continue
  [ -f $E/STOP ] && exit 0
  [ -f $E/openings.bin ] || cp $D/openings.bin $E/openings.bin
  rm -rf $E/data/x$g
  echo "x$g start $(date +%T)" >> $E/gen.status
  $BIN lattice-gen --out $E/data/x$g --onnx $NET --secs 0 --start-turn-mean 10 --seed $((5000 + g)) --pool $E/openings.bin \
    --n1 800 --n2 20 --target-t1 9000 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000 \
    --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 \
    --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p ${BP:-16} --t2-backfill ${BF:-48} > $E/data/x$g.log 2>&1
  st=$?
  [ $st = 0 ] && touch $E/data/x$g/DONE
  echo "x$g end $(date +%T) status $st" >> $E/gen.status
  [ $st = 0 ] || exit 1
done
