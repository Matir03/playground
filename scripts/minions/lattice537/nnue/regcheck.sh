#!/bin/bash
# Regression check (2026-11-01): every cheap-player game since ~03:50 scored 0.05-0.14 (s3, s5, c_slot) vs m5e's 0.328
# (games10, 10-31 22:46, minions-engine.energy). Same command and seed as games10 (m5e, seed-rule walk, 2000 vs prod
# 800, seed 9601), on the old binary (.energy) and the current one (.slot).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m5e/n8.bin:$G"
for b in slot energy; do
  [ -f $O/rc_$b.done ] || { python3 $S/chunked_match.py $O/minions-engine.$b steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 \
    --seed 9601 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/rc_$b.jsonl > $O/rc_$b.log 2>&1 && touch $O/rc_$b.done; }
  echo "$(date +%H:%M) regcheck m5e games10 command on minions-engine.$b (was 0.328 on .energy): $(grep '^A score' $O/rc_$b.log || tail -1 $O/rc_$b.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/rc_$b.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) regcheck done" >> $R
