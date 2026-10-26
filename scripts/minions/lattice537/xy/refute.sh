#!/bin/bash
# Does shrinkage hide refutations? (2026-10-25) On the 20 largest disputed gaps (r3_posts.bin: A's post, B's post per
# position), each rule searches the opponent's position at 100..800 visits; compared with the 16k plain-max value
# (r3_posts.jsonl). Usage: refute.sh DIR SPEC_A SPEC_B
cd /home/matir/playground
O=${1:?}; A=${2:?}; B=${3:?}
while pgrep -x round2.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; BIN=$D/xy/minions-engine
for v in a:$A b:$B; do
  n=${v%%:*}; spec=${v#*:}
  [ -f $O/rf_$n.done ] && continue
  $BIN lattice-pick --spec $spec --positions $O/r3_posts.bin --first 0 --count 999 --threads 6 --inflight 16 \
    --checkpoints 100,200,400,800 --out $O/rf_$n.jsonl --refs $O/rf_$n.refs.bin > $O/rf_$n.log 2>&1 && touch $O/rf_$n.done
done
echo "$(date +%H:%M) refute done" >> $O/status
