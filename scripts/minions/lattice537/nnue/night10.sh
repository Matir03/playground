#!/bin/bash
# Wide root at TRUE equal time (2026-11-01). eqwide2's 16-game calibration mis-set w64i16 to 7450 visits (2.85x prod's
# time); from the in-run per-visit costs (w64i16 2.29 ms/visit, prod ~5.8 s/turn) equal time is ~2500 visits. Same
# seed as eqwide2's eq arms (9611; matches are deterministic per seed, so paired with w16 0.266 at 2200): w64i16 PUCT
# and w64i16 + bsn (v* now cached per node: bsn_pick was 2.8 ms/pick at 5000 root children). Then bsn at pw16 with
# games10's seed (9601; m5e PUCT 0.328 there).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x night8.sh > /dev/null || pgrep -x night5.sh > /dev/null || pgrep -x night4.sh > /dev/null || pgrep -x seedchk.sh > /dev/null; do sleep 60; done
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for v in "w64i16|64/0.5|,pwi=16|2500|9611" "w64i16bsn|64/0.5|,pwi=16,bsn=1|2500|9611" "w16bsn|16/0.5|,bsn=1|2000|9601"; do
  IFS='|' read -r tag pw extra n1 sd <<< "$v"
  A="pw=$pw:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1$extra@$O/m5e/n8.bin:$G"
  [ -f $O/n10_$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 $n1 --n1-b 800 --pairs 32 --threads 16 \
    --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/n10_$tag.jsonl > $O/n10_$tag.log 2>&1 && touch $O/n10_$tag.done; }
  echo "$(date +%H:%M) night10 $tag (pw $pw$extra, A $n1 vs B 800, seed $sd): $(grep '^A score' $O/n10_$tag.log || tail -1 $O/n10_$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/n10_$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night10 done" >> $R
