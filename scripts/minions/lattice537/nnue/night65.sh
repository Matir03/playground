#!/bin/bash
# Narrow NNUE at equal CPU (2026-11-03): m6e512 is -0.10 at equal visits (night63: -0.102/-0.102) but 1.4-1.8x cheaper per
# visit -> m6e512 fc1 at 3200 vs prod 800, seeds 9601/10011, paired with m6e fc1 at 2000 (g68_m6e_*).
cd /home/matir/playground
while pgrep -x night63.sh > /dev/null || pgrep -x tput5.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.ceil
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,fc=1@$O/m6e512/n8.bin:$G"
for sd in 9601 10011; do
  tag=g69_m6e512_3200_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 3200 --n1-b 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night65 cheap m6e512 fc1 3200 vs prod 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | minus m6e 2000: $(python3 $S/nnue/paired.py $O/g68_m6e_$sd.jsonl $O/$tag.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*') | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night65 done" >> $R
