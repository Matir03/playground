#!/bin/bash
# Quick eval: champion gen 1356 vs gen 660, 16 pairs (32 games) at the gate's settings; then resume the cycle.
cd /home/matir/playground
D=data/models/minions/lattice537
O=$D/deep/eval660
source scripts/ort-env.sh > /dev/null 2>&1
VP="pw=16/0.5:vprior=100:"
echo "start $(date +%T)" > $O/status
python3 $D/chunked_match.py ./target/release/minions-engine steps-match --a $VP$D/nets/gen1356 --b $VP$D/nets/gen660 \
  --pairs 16 --n1 800 --threads 24 --seed 660123 --opening-turns 2 --even-bid --game-log $O/games.jsonl > $O/match.log 2>&1
echo "match exit $? $(date +%T)" >> $O/status
grep '^A score' $O/match.log >> $O/status
rm -f $D/STOP
setsid nohup bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
echo "cycle restarted $(date +%T)" >> $O/status
