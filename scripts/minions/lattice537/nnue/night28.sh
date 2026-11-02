#!/bin/bash
# Bisect (2026-11-02): vlk=2 with pinned host staging OFF (LATTICE_PINNED=0; f115dde came after the older .slot binary).
# (0.312 vs 0.414 over 3 seeds). vlk=1 (visit-only: pending visits count in the exploration term) and vlk=2 (none,
# isolates the binary) on the .vlk binary, m6e 2000 vs prod 800, 3 seeds, paired vs vlk=0 (g29_n2000) and vs the
# older binary (g13_m6e*).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.vlk
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night27.sh > /dev/null; do sleep 30; done
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for k in 2; do
  for v in "9601|g13_m6e" "10011|g13_m6e_s2" "10021|g13_m6e_s3"; do
    IFS='|' read -r sd old <<< "$v"; tag=g31_nopin_vlk${k}_$sd
    [ -f $O/$tag.done ] || { LATTICE_PINNED=0 python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,vlk=$k@$O/m6e/n8.bin:$G" \
      --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night28 vlk=$k seed $sd (m6e 2000 vs prod 800, pinned off): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs vlk0: $(pd g29_n2000_$sd $tag) | vs old binary: $(pd $old $tag)" >> $R
  done
done
echo "$(date +%H:%M) night28 done" >> $R
