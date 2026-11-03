#!/bin/bash
# bsn scaling + calibration (2026-11-03, user: test bsn's scaling and its calibration across scale, then choose between
# bsn and max/power-mean). bsn (bsnw12 flags on qprp2) vs max h2h at 800 / 1600 / 3200, 3 seeds -- the same design as
# p=16 vs max (0.438 / 0.522 / 0.604; 6400 0.672). Calibration per arm and scale: calib.py on the logs.
cd /home/matir/playground
while pgrep -x night58.sh > /dev/null || pgrep -x tput1.sh > /dev/null || pgrep -x tput2.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.bpn
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
P="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+bsn=1+tsso=1+bspk=100000+tsa=0.0135:vprior=100:$G"
for nv in 800 1600 3200; do
  for sd in 9601 10011 10021; do
    tag=g63_h2h_bsn_${nv}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$P" --b "$Q" --n1 $nv --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night60 bsn vs max head-to-head at $nv seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
  done
  echo "$(date +%H:%M) night60 calib $nv: $(python3 $S/nnue/calib.py a bsn@$nv $O/g63_h2h_bsn_${nv}_*.jsonl) || $(python3 $S/nnue/calib.py b max@$nv $O/g63_h2h_bsn_${nv}_*.jsonl)" >> $R
done
echo "$(date +%H:%M) night60 done" >> $R
