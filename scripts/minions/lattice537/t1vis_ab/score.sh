#!/bin/bash
# Score each arm's final net on data none of them trained on (gens 556-557).
cd /home/matir/playground
D=data/models/minions/lattice537; X=$D/t1vis_ab; PY=python/.venv/bin/python
until grep -q "^done" $X/replay.log && [ -f $D/data/gen557/DONE ]; do grep -q failed $X/replay.log && exit 1; sleep 30; done
for arm in v0 v64 v128 cycle; do
  n=$X/$arm/gen555; [ $arm = cycle ] && n=$D/nets/gen555
  $PY python/minions_lattice_learner.py --data $D/data/gen556 $D/data/gen557 --t1 $n/net.pt --t1-arch pos:96x8 --init $n/t2.pt --arch 96x6 \
    --out $X/score_tmp --epochs 0 --lr 1e-9 --seed 1 --t1-batch 256 --lview --t1-node --energy-weight 0.2 --holdout-every 2 > $X/score_$arm.log 2>&1
  echo "$arm $(grep '^holdout before' $X/score_$arm.log)"
  rm -rf $X/score_tmp
done
