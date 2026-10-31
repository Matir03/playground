#!/bin/bash
# After n8data.sh: train the quantized NNUE (L1 1024, 8 epochs), export, parity, then the guided-walk quality test on
# the 60 held-out deep positions (k up to 4096, PUCT c 1.0, tau 0.03) -> rw_quality.py vs tier 2's first k.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537
while [ ! -f $O/data.done ] || [ -f $O/minions-engine.next ]; do sleep 120; done
taskset -c 0-11 nice -n 5 python/.venv/bin/python $S/nnue/n8train.py --rows $O/rows_deep.bin $O/rows_open.bin --out $O/l1024 --l1 1024 --epochs 8 --threads 12 > $O/l1024.log 2>&1
$O/minions-engine n8-check --net $O/l1024/n8.bin --cases $O/l1024/parity.jsonl >> $O/l1024.log 2>&1
taskset -c 0-11 $O/minions-engine rw-value --positions $D/deep/positions.bin --net $D/nets/gen1356 --count 60 --k 4096 --secs 60 --threads 8 \
  --guide-tau 0.03 --guide-c 1.0 --nnue8 $O/l1024/n8.bin > $O/l1024_guided.jsonl 2> $O/l1024_guided.err
python/.venv/bin/python $S/rw_quality.py $O/l1024_guided.jsonl $D/deep/run32k/trees > $O/l1024_guided.quality 2>&1
echo done > $O/pipe.done
