#!/bin/bash
# Match queue: each line of queue2.txt is "<name> <binary> <pairs> <seed> <A spec> <B spec>" (specs without the net dir:
# NET is appended when a spec ends in ":"). Runs them one at a time when no other match holds the GPU; results in results.txt. Exits when empty.
cd /home/matir/playground
D=data/models/minions/lattice537
Q=$D/deep/queue
source scripts/ort-env.sh > /dev/null 2>&1
NET=${NET:-$D/nets/gen1356}
while :; do
  while ps -eo args | grep -qE "^python3 .*chunked_match.py|^/bin/bash .*(tscdf|backup)_match.sh|^\./target-ts/release/minions-engine lattice-gen|^python/\.venv/bin/python python/minions_lattice_learner.py"; do sleep 30; done
  line=$(grep -v '^#' $Q/queue2.txt | grep -v '^$' | head -1)
  [ -z "$line" ] && { echo "queue empty $(date +%T)" >> $Q/results.txt; exit 0; }
  sed -i "0,/^$(printf '%s' "$line" | sed 's/[^^]/[&]/g; s/\^/\\^/g')\$/s//# done: &/" $Q/queue2.txt
  read -r name bin pairs seed A B <<< "$line"
  echo "$name start $(date +%T): A=$A B=$B pairs $pairs seed $seed" >> $Q/results.txt
  # A spec ending in ':' gets NET appended; otherwise it names its own net.
  [[ $A == *: ]] && A="$A$NET"; [[ $B == *: ]] && B="$B$NET"
  python3 $D/chunked_match.py $bin steps-match --a "$A" --b "$B" --pairs $pairs --n1 ${N1:-800} --threads 24 --seed $seed \
    --opening-turns 2 --even-bid --game-log $Q/$name.jsonl > $Q/$name.log 2>&1
  echo "$name: $(grep '^A score' $Q/$name.log) ($(date +%T))" >> $Q/results.txt
done
