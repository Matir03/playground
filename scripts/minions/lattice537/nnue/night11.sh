#!/bin/bash
# Slot heads at EQUAL TIME, paired by seed (2026-11-01). seedchk: m5e scores 0.172 at seed 10011 (0.328 at 9601) --
# the slot arms at 10011 (s3 0.125, s5 0.141, s5+scr05 0.047) are only -0.03..-0.05 vs per-child, and much faster
# (s5+scr05 1.6 s/turn vs m5e 4.7). Equal time with m5e per-child 2000 visits (~4.7 s/turn): s5 + scr 0.05 at 6000,
# s5 + slv at 3500, s3 + slv at 3500; all seed 10011, 32 pairs vs prod 800.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x night10.sh > /dev/null || pgrep -x night8.sh > /dev/null || pgrep -x night5.sh > /dev/null || pgrep -x night4.sh > /dev/null; do sleep 60; done
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
# concurrent games by visits (n6000 at 16 games hit 27 GB): 8 at 6000, 12 at 3500
for v in "s5scr|s5|,scr=0.05|6000|8" "s5slv|s5|,slv=1|3500|12" "s3slv|s3|,slv=1|3500|12"; do
  IFS='|' read -r tag head extra n1 th <<< "$v"
  A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,slot=$O/$head/slot.bin$extra@$O/m5e/n8.bin:$G"
  [ -f $O/n11_$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 $n1 --n1-b 800 --pairs 32 --threads $th \
    --seed 10011 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/n11_$tag.jsonl > $O/n11_$tag.log 2>&1 && touch $O/n11_$tag.done; }
  echo "$(date +%H:%M) night11 $tag (slot $head$extra, A $n1 vs B 800, seed 10011; m5e per-child 2000 there 0.172 at ~4.7 s/turn): $(grep '^A score' $O/n11_$tag.log || tail -1 $O/n11_$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/n11_$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night11 done" >> $R
