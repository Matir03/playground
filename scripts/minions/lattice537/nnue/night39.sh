#!/bin/bash
# Production balance, other direction (2026-11-02): pw 8 at 1600 LOST (0.47/0.44 at ~2.4x time) -> widenings are worth
# more than tier-1 visits. MORE widening per visit at equal visits: pw 24/0.5 and 32/0.5 at 800 vs prod 800 (16/0.5).
# 3 seeds each: pw 8/0.5 at 1600 visits; pw 16/0.4 at 1600 visits. secs/turn reported for equal-time reading
# (prod 1600 at pw 16/0.5 scored 0.573 at ~2x time: night21).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night38.sh > /dev/null; do sleep 30; done
for arm in "pw24|pw=24/0.5" "pw32|pw=32/0.5"; do
  IFS='|' read -r name pw <<< "$arm"
  for sd in 9601 10011 10021; do
    tag=g42_${name}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$pw:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G" --b "$Q" \
      --n1 800 --n1-b 800 --pairs 32 --threads 32 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night39 prod $name 800 vs prod 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
  done
done
echo "$(date +%H:%M) night39 done" >> $R
