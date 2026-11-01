#!/bin/bash
# User 2026-11-01: does bsn beat production's tier 1 at a much wider tier 2? pw32 was even (0.516); now qprp2 pw256,
# bsnw12 tier 1 vs max-backup PUCT, gen1365 both seats, 800 visits, 32 pairs.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt
BSN="pw=256/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+bsn=1+tsso=1+bspk=100000+tsa=0.0135:vprior=100:$G"
PRD="pw=256/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
python3 $S/chunked_match.py $BIN steps-match --a "$BSN" --b "$PRD" --n1 800 --pairs 32 --threads 32 --seed 9901 --lattice-inflight 16 \
  --openings $D/openings_even256.bin --even-bid --game-log $O/bsn256.jsonl > $O/bsn256.log 2>&1
echo "$(date +%H:%M) bsn256 bsn tier 1 vs production tier 1, both qprp2 pw256, 800 visits: $(grep '^A score' $O/bsn256.log || tail -1 $O/bsn256.log)" >> $R
