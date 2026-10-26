#!/bin/bash
# Smoke test of exclusive large-tree self-play (2026-10-25): --keep-tree (the played turn's tier-1 search goes on as the
# next turn's) + --harvest-t1 (every tier-1 node one record, final statistics, when it leaves the search; the root at
# its turn's end) + the t2 harvest with kid targets. 600 s on gen1365.
cd /home/matir/playground
while pgrep -x run2.sh > /dev/null || pgrep -fx "/bin/bash scripts/minions/lattice537/shrink/run.sh" > /dev/null; do sleep 20; done
WATCH=xsmoke.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/xchain/smoke
rm -rf "${O:?}"; cp $D/openings.bin $O.pool.bin
/usr/bin/time -v $D/xchain/minions-engine lattice-gen --out $O --onnx $D/nets/gen1365 --secs 600 --start-turn-mean 10 \
  --seed 91 --pool $O.pool.bin --n1 4000 --n2 20 --stepwise --step-search --step-n1 4000 --rooted-frac 0 \
  --value-prior-tau 100 --lview --workers 8 --games 2 --inflight 16 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph \
  --backup-p inf --harvest-min 400 --random-handicap --keep-tree --harvest-t1 --energy-min-visits 800 \
  --harvest-kid-turns 1 --harvest-implicit --step-uniform-frac 0.25 > $O.log 2>&1
echo "exit $?" >> $O.log
