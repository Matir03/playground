#!/bin/bash
# 274 function-matched into the lattice view (2026-10-06/07).
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537
until [ -f $D/teacher_lv/DONE ]; do sleep 30; done
python/.venv/bin/python python/minions_lattice_learner.py --data $D/teacher_lv --lview --teacher $D/nets/gen274 \
  --t1 $D/nets/gen274/net.pt --t1-arch pos:64x6 --init $D/nets/gen274/t2.pt --arch 64x4 \
  --out $D/nets/t274lv.tmp --epochs 2 --lr 1e-3 --seed 274 --energy-weight 0.2 > $D/nets/t274lv.train.log 2>&1 \
  && mv $D/nets/t274lv.tmp $D/nets/t274lv
echo "exit $?" >> $D/nets/t274lv.train.log
timeout 2400 ./target/release/minions-engine steps-match --a $D/nets/t274lv --b $D/nets/gen274 --pairs 32 --n1 100 --threads 16 --seed 274008 2>&1 | grep -E "A score|Error" >> $D/nets/t274lv.train.log
echo done >> $D/nets/t274lv.train.log
