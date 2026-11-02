#!/bin/bash
# pw 32 at EQUAL TIME (2026-11-02): pw 32 at 800 scored 0.453/0.406/0.445 at 2.3-2.4 vs 3.7-3.9 s/turn (~38% cheaper).
# pw 32/0.5 at 1280 visits vs prod 800 (16/0.5), 3 seeds.
# 3 seeds each: pw 8/0.5 at 1600 visits; pw 16/0.4 at 1600 visits. secs/turn reported for equal-time reading
# (prod 1600 at pw 16/0.5 scored 0.573 at ~2x time: night21).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night40.sh > /dev/null; do sleep 30; done
for arm in "pw32t|pw=32/0.5"; do
  IFS='|' read -r name pw <<< "$arm"
  for sd in 9601 10011 10021; do
    tag=g44_${name}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$pw:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G" --b "$Q" \
      --n1 1280 --n1-b 800 --pairs 32 --threads 32 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night41 prod $name 1280 vs prod 800 (equal time) seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
  done
done
echo "$(date +%H:%M) night41 done" >> $R
