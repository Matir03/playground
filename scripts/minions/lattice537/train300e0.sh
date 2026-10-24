#!/bin/bash
# gen 300: champion 274 redistilled on lattice-view Athenan data (2026-10-06).
cd /home/matir/playground
D=data/models/minions/lattice537
python/.venv/bin/python python/minions_lattice_learner.py --data $D/distill_lv --lview \
  --t1 $D/nets/gen274/net.pt --t1-arch pos:64x6 --init $D/nets/gen274/t2.pt --arch 64x4 \
  --out $D/nets/gen300e0.tmp --epochs 2 --lr 1e-3 --seed 300 --energy-weight 0 > $D/nets/gen300e0.train.log 2>&1 \
  && mv $D/nets/gen300e0.tmp $D/nets/gen300e0
echo "exit $?" >> $D/nets/gen300e0.train.log
source scripts/ort-env.sh > /dev/null
timeout 2400 ./target/release/minions-engine steps-match --a $D/nets/gen300e0 --b $D/nets/gen274 --pairs 32 --n1 100 --threads 16 --seed 300007 2>&1 | grep -E "A score|Error" >> $D/nets/gen300e0.train.log
