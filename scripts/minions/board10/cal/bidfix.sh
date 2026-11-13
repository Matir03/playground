#!/bin/bash
# bidfix (2026-11-13): the eval's greedy seat bid from A's money-blind steps head, so the averaged even bid left one
# seat dollars ahead (gen 68 vs greedy: first mover won 30/32). At the next generation boundary: stop the cycle,
# install the fixed binary (a solver seat takes the other player's bid; MATCH_MONEY_JITTER moves each pair's bid by
# +-J dollars; bin/minions-engine.bidfix-staged, old kept as bin/minions-engine.pre-bidfix), rerun gen 68 vs greedy
# with the fixed bid and no jitter (same seed: the bug's effect alone), then with jitter 3, then restart.
cd /home/matir/playground
D=data/models/minions/board10
S7=scripts/minions/lattice537
n0=$(grep -c "^=== stopped" $D/cycle.log)
touch $D/STOP
until [ "$(grep -c '^=== stopped' $D/cycle.log)" -gt "$n0" ]; do sleep 30; done
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 10; done
cp $D/bin/minions-engine $D/bin/minions-engine.pre-bidfix
cp $D/bin/minions-engine.bidfix-staged $D/bin/minions-engine.tmp && mv $D/bin/minions-engine.tmp $D/bin/minions-engine
source scripts/ort-env.sh > /dev/null
source <(grep '^export' scripts/minions/board10/start_cycle.sh)
VP="$PW_SPEC"vprior=100:
for j in 0 3; do
  MATCH_MONEY_JITTER=$j MATCH_LOCKS=gpu_match.lock timeout 3600 python3 $S7/chunked_match.py $D/bin/minions-engine steps-match \
    --a $VP$D/nets/gen68 --b greedy --pairs 16 --n1 800 --threads 16 --seed 68007 --opening-turns 2 --even-bid \
    --game-log $D/explorer/eval68_greedy_bidfix_j$j.jsonl > $D/explorer/eval68_greedy_bidfix_j$j.log 2>&1
  echo "  eval (bid fix, jitter $j): gen 68 vs greedy $(grep '^A score' $D/explorer/eval68_greedy_bidfix_j$j.log || tail -1 $D/explorer/eval68_greedy_bidfix_j$j.log) ($(date +%T))" >> $D/cycle.log
done
rm -f $D/STOP
echo "=== bidfix: eval greedy seat takes the net's bid, MATCH_MONEY_JITTER 3; binary $(git rev-parse --short HEAD) ($(date '+%m-%d %T'))" >> $D/cycle.log
echo "$(date '+%m-%d %T') [board10] eval bid fix (greedy seat bid from a money-blind head) + cash jitter +-3 per pair; reran gen 68 vs greedy (see cycle.log); old binary bin/minions-engine.pre-bidfix" >> data/models/minions/lattice537/overnight.md
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
