#!/bin/bash
# Why does production stop scaling past 1600 visits? (2026-11-02: 1600 0.570, 3200 0.580 vs 800, 5 seeds.) Suspect: max
# backup over a deeper tree (more one-visit children -> more upward bias). Prod 3200 with tier-1 backup power-mean
# p=8 and p=4 (t1x bp) vs prod 800 (max), 3 seeds; compare with prod 3200 max (g45, 0.575).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night45.sh > /dev/null; do sleep 30; done
for p in 8 4; do
  for sd in 9601 10011 10021; do
    tag=g49_bp${p}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:quickp:t1x=bp=$p+rp=0.5+rl=2:vprior=100:$G" --b "$Q" --n1 3200 --n1-b 800 \
      --pairs 32 --threads 32 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night46 prod 3200 bp=$p vs prod 800 (max) seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
  done
done
echo "$(date +%H:%M) night46 done" >> $R
