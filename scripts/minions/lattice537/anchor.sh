#!/bin/bash
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537
for a in $@; do for b in $D/nets/gen100 data/models/minions/steps/nets/gen537/value_sparse.onnx; do
  echo "A gen$a B $(basename $(dirname $b))/$(basename $b)"
  timeout 2400 ./target/release/minions-engine steps-match --a $D/nets/gen$a --b $b --pairs 32 --n1 100 --threads 16 --seed $((a * 13 + 5)) 2>&1 | grep -E "A score|Error"
done; done
echo done
