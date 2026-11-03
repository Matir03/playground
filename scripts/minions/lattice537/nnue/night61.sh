#!/bin/bash
# Strength of the faster legality (2026-11-03): cheap m6e with rx=1, fc=3, fxt=64 (CPU per visit ~-40% vs rx1, more
# vs default) at 2000 visits vs production 800 (qprp2), 3 seeds; paired with m6e default (g13_m6e*, same seeds).
# Expect ~equal quality per visit and faster turns (s/turn logged).
cd /home/matir/playground
while pgrep -x night60.sh > /dev/null || pgrep -x tput2.sh > /dev/null || pgrep -x tput1.sh > /dev/null || pgrep -x night58.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.ceil
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,rx=1,fc=3,fxt=64@$O/m6e/n8.bin:$G"
i=0
for sd in 9601 10011 10021; do
  i=$((i + 1)); base=$O/g13_m6e.jsonl; [ $i -gt 1 ] && base=$O/g13_m6e_s$i.jsonl
  tag=g64_fc3_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night61 m6e fc3+fxt64 2000 vs prod 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs m6e default: $(python3 $S/nnue/paired.py $base $O/$tag.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*') | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ') | base s/turn: $($PY $S/nnue/secs_per_visit.py $base | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night61 done" >> $R
