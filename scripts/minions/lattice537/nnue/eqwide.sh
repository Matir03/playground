#!/bin/bash
# User 2026-11-01: equal-time VERY WIDE NNUE tier 2 vs production. Cheap player (m5e, seed-rule walk wq+lz) with tier-1
# widening pw=64/0.5 and pw=256/0.5 (16/0.5 is the default): 8 pairs at 2000 visits to measure s/turn, then the visit
# count giving production's s/turn (both sides measured in the same match), then 32 pairs. Tier 1 is PUCT (bsn not
# in production bsn = PUCT at pw16/32/256); then the same with bsn tier 1 (cheap bsn=1, ported 2026-11-01).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x night7c.sh > /dev/null || pgrep -x night7b.sh > /dev/null || pgrep -x gpucap.sh > /dev/null || pgrep -x night7.sh > /dev/null || pgrep -x t1sweep.sh > /dev/null || pgrep -x night6b.sh > /dev/null || pgrep -x night6.sh > /dev/null; do sleep 60; done
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
for pw in 64/0.5 256/0.5; do
  tag=w${pw%%/*}
  # concurrent games: 32 at pw64/6350 visits reached 23 GB RSS (killed 04:32); 8 for pw64, 4 for pw256
  TH=8; [ "$tag" = w256 ] && TH=4
  m() {  # m <name> <n1> <pairs> <seed>
    [ -f $O/eq_$1.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=$pw:cheap=$W@$O/m5e/n8.bin:$G" --b "$Q" --n1 $2 --n1-b 800 \
      --pairs $3 --threads $TH --seed $4 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/eq_$1.jsonl \
      > $O/eq_$1.log 2>&1 && touch $O/eq_$1.done; }
  }
  [ -f $O/eq_${tag}_cal.th$TH ] || { rm -f $O/eq_${tag}_cal.done; touch $O/eq_${tag}_cal.th$TH; }
  m ${tag}_cal 2000 8 9501
  read sa sb <<< "$($PY $S/nnue/secs_per_visit.py $O/eq_${tag}_cal.jsonl | awk '{t[$1]=$3} END {print t["a"], t["b"]}')"
  n1=$(python3 -c "print(max(200, int(2000 * $sb / max($sa, 1e-6) / 50) * 50))")
  echo "$(date +%H:%M) eqwide $tag calibration at 2000: A $sa s/turn, B $sb s/turn -> equal time n1 $n1 ($(grep '^A score' $O/eq_${tag}_cal.log | cut -c1-60))" >> $R
  m ${tag}_eq $n1 32 9511
  echo "$(date +%H:%M) eqwide $tag (pw $pw, A $n1 vs B 800, equal time): $(grep '^A score' $O/eq_${tag}_eq.log || tail -1 $O/eq_${tag}_eq.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/eq_${tag}_eq.jsonl | tr '\n' ' ')" >> $R
  W0=$W; W="$W,bsn=1"
  m ${tag}_bsn $n1 32 9521
  W=$W0
  echo "$(date +%H:%M) eqwide $tag + bsn tier 1 (pw $pw, A $n1 vs B 800, equal time): $(grep '^A score' $O/eq_${tag}_bsn.log || tail -1 $O/eq_${tag}_bsn.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/eq_${tag}_bsn.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) eqwide done" >> $R
