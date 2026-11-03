#!/bin/bash
# Strength of the narrow NNUE (2026-11-03): night64 showed rx=1 costs ~0.08 (seed 10021: def 0.328, fc1 0.297, rx1 0.250,
# rx1fc1 0.234) -> legality fc=1 with the exact resolve. m6e512 vs m6e (current binary), both cheap fc1 at 2000 vs prod
# 800, seeds 9601/10011/10021 (m6e on 10021 = night64's g67_fc1_10021); paired per seed.
cd /home/matir/playground
while pgrep -x tput4.sh > /dev/null || pgrep -x night64.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.ceil
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
[ -f $O/g68_m6e_10021.done ] || { cp $O/g67_fc1_10021.jsonl $O/g68_m6e_10021.jsonl; cp $O/g67_fc1_10021.log $O/g68_m6e_10021.log; touch $O/g68_m6e_10021.done; }
for sd in 9601 10011 10021; do
  for net in m6e512 m6e; do
    A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,fc=1@$O/$net/n8.bin:$G"
    tag=g68_${net}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night63 cheap $net fc1 2000 vs prod 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
  done
  echo "$(date +%H:%M) night63 seed $sd m6e512 minus m6e: $(python3 $S/nnue/paired.py $O/g68_m6e_$sd.jsonl $O/g68_m6e512_$sd.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*')" >> $R
done
echo "$(date +%H:%M) night63 done" >> $R
