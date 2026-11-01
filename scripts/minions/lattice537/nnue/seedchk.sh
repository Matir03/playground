#!/bin/bash
# Seed control (2026-11-01): regcheck showed games are deterministic per seed (same 21-43 on both binaries). The slot
# arms (0.125-0.141) and c_slot (0.141) used seeds 10011/10021; m5e's 0.328 used 9601. m5e at 10011 and 10021.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
while pgrep -x eqwide2.sh > /dev/null || pgrep -x regcheck.sh > /dev/null; do sleep 60; done
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m5e/n8.bin:$G"
for sd in 10011 10021; do
  [ -f $O/sc_$sd.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 \
    --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/sc_$sd.jsonl > $O/sc_$sd.log 2>&1 && touch $O/sc_$sd.done; }
  echo "$(date +%H:%M) seedchk m5e at seed $sd (slot arms at this seed 0.125-0.141; m5e at 9601 0.328): $(grep '^A score' $O/sc_$sd.log || tail -1 $O/sc_$sd.log)" >> $R
done
echo "$(date +%H:%M) seedchk done" >> $R
