#!/bin/bash
# Complete the 3-seed table (2026-11-02): m6e at seed 10021, then m6e-m7e / m6e-m8e / m7w-m7e paired over all seeds.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night17.sh > /dev/null; do sleep 60; done
[ -f $O/g13_m6e_s3.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m6e/n8.bin:$G" \
  --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed 10021 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/g13_m6e_s3.jsonl > $O/g13_m6e_s3.log 2>&1 && touch $O/g13_m6e_s3.done; }
echo "$(date +%H:%M) night18 m6e seed 10021: $(grep '^A score' $O/g13_m6e_s3.log || tail -1 $O/g13_m6e_s3.log)" >> $R
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for pair in "m7e-m6e|g13_m6e g20_m7e|g13_m6e_s2 g20_m7e_s2|g13_m6e_s3 g20_m7e_s3" "m8e-m6e|g13_m6e g21_m8e|g13_m6e_s2 g21_m8e_s2|g13_m6e_s3 g21_m8e_s3" \
            "m6e-m5e|rc_slot g13_m6e|sc_10011 g13_m6e_s2|sc_10021 g13_m6e_s3"; do
  IFS='|' read -r name p1 p2 p3 <<< "$pair"
  d=$(for p in "$p1" "$p2" "$p3"; do pd $p; done | tr '\n' ' ')
  echo "$(date +%H:%M) night18 paired $name per seed: $d| mean $(echo $d | awk '{s=0; for (i=1;i<=NF;i++) s+=$i; printf "%+.3f", s/NF}')" >> $R
done
echo "$(date +%H:%M) night18 done" >> $R
