#!/bin/bash
# Replicate the joint-trunk result (2026-11-01): m6tj1 (joint trunk, own images) vs m5e head to head, both cheap
# seed-rule walks at 2000 visits, 64 pairs; then a 32-pair replicate of m6tj1 vs production 800 (seed 9601: paired with m5e 0.328 there). h2h 16 concurrent games (two cheap players per game).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
while pgrep -x satcap2.sh > /dev/null || pgrep -x night5b.sh > /dev/null || pgrep -x night5.sh > /dev/null || pgrep -x night4.sh > /dev/null || pgrep -x eqwide.sh > /dev/null || pgrep -x gpucap.sh > /dev/null \
  || pgrep -x night7.sh > /dev/null || pgrep -x t1sweep.sh > /dev/null; do sleep 60; done
J="pw=16/0.5:cheap=$W@$O/m6tj1/n8.bin:$O/jx_m6tj1"
M="pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G"
[ -f $O/h2h_tj1_m5e.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$J" --b "$M" --n1 2000 --n1-b 2000 --pairs 64 --threads 16 --seed 9991 \
  --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/h2h_tj1_m5e.jsonl > $O/h2h_tj1_m5e.log 2>&1 && touch $O/h2h_tj1_m5e.done; }
echo "$(date +%H:%M) night8 m6tj1 vs m5e head to head (2000 each): $(grep '^A score' $O/h2h_tj1_m5e.log || tail -1 $O/h2h_tj1_m5e.log)" >> $R
[ -f $O/g16b_m6tj1.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$J" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 9601 \
  --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g16b_m6tj1.jsonl > $O/g16b_m6tj1.log 2>&1 && touch $O/g16b_m6tj1.done; }
echo "$(date +%H:%M) night8 m6tj1 replicate vs prod 800: $(grep '^A score' $O/g16b_m6tj1.log || tail -1 $O/g16b_m6tj1.log)" >> $R
echo "$(date +%H:%M) night8 done" >> $R
