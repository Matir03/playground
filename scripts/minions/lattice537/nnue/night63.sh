#!/bin/bash
# Strength of the narrow NNUEs (2026-11-03): cheap rx1 fc1 at 2000 visits with m6e512 / m6e256 vs prod 800 (qprp2),
# the night61 seeds -> paired with g64_fc1 (m6e) on the same seeds; s/turn logged.
cd /home/matir/playground
while pgrep -x n8narrow.sh > /dev/null || pgrep -x tput4.sh > /dev/null || pgrep -x night61.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.ceil
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for net in m6e512 m6e256; do
  [ -f $O/$net/n8.bin ] || continue
  A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,rx=1,fc=1@$O/$net/n8.bin:$G"
  for sd in 9601 10011 10021; do
    tag=g66_${net}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    pd=$(python3 $S/nnue/paired.py $O/g64_fc1_$sd.jsonl $O/$tag.jsonl | grep -o "diff [-+0-9.]* +- [0-9.]*")
    echo "$(date +%H:%M) night63 cheap $net fc1 2000 vs prod 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs m6e fc1: $pd | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
  done
done
echo "$(date +%H:%M) night63 done" >> $R
