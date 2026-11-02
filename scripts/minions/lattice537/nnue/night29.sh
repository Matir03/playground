#!/bin/bash
# Virtual loss vs batching (2026-11-02): virtual loss alone costs ~0.10 at 2000 (vlk=2 reproduces the older binary's
# games exactly), but without it in-flight descents collide (~8 rows/call). The strength/batch trade-off: vlk=0 at
# in-flight 4 and 8 (in-flight 16 = g29_n2000), m6e 2000 vs prod 800, 3 seeds, paired vs vlk=2 (g30_vlk2); rows/call
# from the runner report.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.vlk
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night27.sh > /dev/null; do sleep 30; done
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for inf in 4 8; do
  for sd in 9601 10011 10021; do
    tag=g32_if${inf}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m6e/n8.bin:$G" \
      --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night29 vl in-flight $inf seed $sd (m6e 2000 vs prod 800): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs no-vl: $(pd g30_vlk2_$sd $tag) | $(grep -o '[0-9.]* rows/call' $O/$tag.log | tail -1)" >> $R
  done
done
echo "$(date +%H:%M) night29 done" >> $R
