#!/bin/bash
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537
until grep -q "^exit" $D/nets/gen300.train.log; do sleep 20; done
for b in $D/nets/gen274 data/models/minions/steps/nets/gen537/value_sparse.onnx; do
  echo "B $b"
  timeout 2400 ./target/release/minions-engine steps-match --a $D/nets/gen300 --b $b --pairs 32 --n1 100 --threads 16 --seed 300007 2>&1 | grep -E "A score|Error"
done
echo done
