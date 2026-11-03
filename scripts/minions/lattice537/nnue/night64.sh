#!/bin/bash
# Why is cheap rx1+fc1 weaker than default (night61: paired -0.08/-0.02/-0.20)? Ablation on seed 10021 with the CURRENT
# binary (the default baseline g13_m6e was an older binary): default rx0 fc0, rx1 alone, fc1 alone; 2000 vs prod 800.
cd /home/matir/playground
while pgrep -x n8narrow.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.ceil
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
sd=10021
for v in "def|$W" "rx1|$W,rx=1" "fc1|$W,fc=1"; do
  IFS='|' read -r name opts <<< "$v"
  A="pw=16/0.5:cheap=$opts@$O/m6e/n8.bin:$G"
  tag=g67_${name}_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night64 cheap m6e $name 2000 vs prod 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs old-binary default: $(python3 $S/nnue/paired.py $O/g13_m6e_s3.jsonl $O/$tag.jsonl 2>/dev/null | grep -o 'diff [-+0-9.]* +- [0-9.]*') | this minus rx1fc1: $(python3 $S/nnue/paired.py $O/g64_fc1_$sd.jsonl $O/$tag.jsonl 2>/dev/null | grep -o 'diff [-+0-9.]* +- [0-9.]*') | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night64 done" >> $R
