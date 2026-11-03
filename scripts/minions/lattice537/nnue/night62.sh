#!/bin/bash
# Do the fast cheap configs pay at (roughly) equal time? (2026-11-03: end-to-end visits/s: default m6e 5.9k, fc3 6.3k,
# fc3+slot+pwi4 11.7k, fc3+slot+wod 17.0k.) vs production 800 (qprp2), 3 seeds, s/turn logged: slot+pwi4 at 4000, slot+wod
# at 6000 visits, each with max and with power-mean bpp=16 backup (p=16 lifted production's deep searches).
cd /home/matir/playground
while pgrep -x night61.sh > /dev/null || pgrep -x night60.sh > /dev/null || pgrep -x tput4.sh > /dev/null || pgrep -x night63.sh > /dev/null || pgrep -x tput5.sh > /dev/null || pgrep -x night65.sh > /dev/null || pgrep -x n8narrow.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.ceil
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,fc=1"
# 14:28 pwi4_max 4000 scored 0.094 on 9601 -> one seed per remaining arm (triage), abandon losers early
for v in "wod_max|$W,wod=1|6000" "wod_bpp16|$W,wod=1,bpp=16|6000" "pwi4_bpp16|$W,pwi=4,bpp=16|4000"; do
  IFS='|' read -r name opts nv <<< "$v"
  A="pw=16/0.5:cheap=$opts,slot=$O/s3/slot.bin@$O/m5e/n8.bin:$G"
  for sd in 9601; do
    tag=g65_${name}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 $nv --n1-b 800 --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night62 cheap $name ($nv visits) vs prod 800 seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
  done
done
echo "$(date +%H:%M) night62 done" >> $R
