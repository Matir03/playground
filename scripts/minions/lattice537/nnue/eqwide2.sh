#!/bin/bash
# Equal-time WIDE ROOT vs production (2026-11-01). eqwide's pw64/pw256 widened every tier-1 node that wide (up to 15 GB
# of walks in one search, superlinear s/turn, OOM with bsn). Here only the root is wide; interior nodes use pwi=16
# (production's width). Arms: w16 (control, pw16 everywhere), w64i16, w256i16, w64i16 + bsn. Each: 8 calibration
# pairs at 2000 visits, then the visits matching production's measured s/turn, 32 pairs. 16 concurrent games.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x night7d.sh > /dev/null || pgrep -x regcheck.sh > /dev/null; do sleep 60; done
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for v in "w16|16/0.5|" "w64i16|64/0.5|,pwi=16" "w256i16|256/0.5|,pwi=16" "w64i16bsn|64/0.5|,pwi=16,bsn=1"; do
  IFS='|' read -r tag pw extra <<< "$v"
  W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1$extra"
  m() {  # m <name> <n1> <pairs> <seed>
    [ -f $O/eq2_$1.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=$pw:cheap=$W@$O/m5e/n8.bin:$G" --b "$Q" --n1 $2 --n1-b 800 \
      --pairs $3 --threads 16 --seed $4 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/eq2_$1.jsonl \
      > $O/eq2_$1.log 2>&1 && touch $O/eq2_$1.done; }
  }
  m ${tag}_cal 2000 8 9601
  read sa sb <<< "$($PY $S/nnue/secs_per_visit.py $O/eq2_${tag}_cal.jsonl | awk '{t[$1]=$3} END {print t["a"], t["b"]}')"
  n1=$(python3 -c "print(max(200, int(2000 * $sb / max($sa, 1e-6) / 50) * 50))")
  echo "$(date +%H:%M) eqwide2 $tag calibration at 2000: A $sa s/turn, B $sb s/turn -> equal time n1 $n1 ($(grep '^A score' $O/eq2_${tag}_cal.log | cut -c1-60))" >> $R
  m ${tag}_eq $n1 32 9611
  echo "$(date +%H:%M) eqwide2 $tag (pw $pw$extra, A $n1 vs B 800, equal time): $(grep '^A score' $O/eq2_${tag}_eq.log || tail -1 $O/eq2_${tag}_eq.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/eq2_${tag}_eq.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) eqwide2 done" >> $R
