#!/bin/bash
# eqwide's w64 + bsn arm was OOM-killed 3x at 8 concurrent games (29.5 GB anon RSS, ~3.7 GB/game: bsn's flat selection
# leaves thousands of tier-1 nodes at 2-3 visits, each holding its own walk tree). Rerun at 3 concurrent games
# (~11 GB), same visits (6550, equal time) and seed as eqwide.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x night8.sh > /dev/null || pgrep -x night5.sh > /dev/null || pgrep -x night4.sh > /dev/null || pgrep -x night7d.sh > /dev/null || pgrep -x eqwide.sh > /dev/null; do sleep 60; done
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
[ -f $O/eq_w64_bsn3.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=64/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,bsn=1@$O/m5e/n8.bin:$G" \
  --b "$Q" --n1 6550 --n1-b 800 --pairs 32 --threads 3 --seed 9521 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/eq_w64_bsn3.jsonl > $O/eq_w64_bsn3.log 2>&1 && touch $O/eq_w64_bsn3.done; }
echo "$(date +%H:%M) night9 eqwide w64 + bsn tier 1 rerun (3 concurrent; A 6550 vs B 800, equal time; PUCT arm 0.383): $(grep '^A score' $O/eq_w64_bsn3.log || tail -1 $O/eq_w64_bsn3.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/eq_w64_bsn3.jsonl | tr '\n' ' ')" >> $R
echo "$(date +%H:%M) night9 done" >> $R
