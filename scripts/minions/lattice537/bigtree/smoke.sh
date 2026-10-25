#!/bin/bash
# Large-tree self-play smoke test (2026-10-24): stepwise base moves, each base topped up to 4000 tier-1 visits
# (inherited visits count), max backup, harvest of tier-2 nodes with >= HMIN (400) visits below at every base move;
# lattice-view records (--lview, as the cycle; without it records were written in the old steps view: g1/train1 were invalid).
# Side binary (target-ts). Args: out dir, secs.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537
O=${1:-$D/bigtree/smoke}; SECS=${2:-300}
rm -rf "${O:?}"; mkdir -p $(dirname $O); cp $D/openings.bin $O.pool.bin
/usr/bin/time -v ${BIN:-./target-ts/release/minions-engine} lattice-gen --out $O --onnx ${NET:-$D/nets/gen1365} --secs $SECS --start-turn-mean 10 \
  --seed 77 --pool $O.pool.bin --n1 4000 --n2 20 --stepwise --step-search --step-n1 4000 --rooted-frac 0 \
  --value-prior-tau 100 --workers 8 --games 2 --inflight 16 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph \
  --backup-p inf --harvest-min ${HMIN:-400} --random-handicap --lview $EXTRA > $O.log 2>&1
echo "exit $?" >> $O.log
