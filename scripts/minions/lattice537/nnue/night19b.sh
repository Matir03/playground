#!/bin/bash
# Per-visit CPU of the cheap search IN A MATCH (2026-11-02): the walk is ~150 us/turn but the cheap search costs
# ~1.1-2.9 ms CPU per t1 visit. m6e 2000 vs prod 800 on a 5th seed (10041; also extends m6e's table), with a
# system-wide flat perf profile for 120 s mid-match (symbolized afterwards).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
( sleep 100; p=$(pgrep -n -x minions-engine); perf record -F 999 -p $p -o $SP/match.perf -- sleep 45 > $SP/match.perf.log 2>&1 ) &
[ -f $O/g13_m6e_s5.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m6e/n8.bin:$G" \
  --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 10041 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/g13_m6e_s5.jsonl > $O/g13_m6e_s5.log 2>&1 && touch $O/g13_m6e_s5.done; }
wait
echo "$(date +%H:%M) night19b m6e seed 10041 (perf'd): $(grep '^A score' $O/g13_m6e_s5.log || tail -1 $O/g13_m6e_s5.log) | profile in $SP/match.perf" >> $R
echo "$(date +%H:%M) night19b done" >> $R
