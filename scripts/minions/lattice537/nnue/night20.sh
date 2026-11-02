#!/bin/bash
# Does the cheap player scale with visits? (2026-11-02) The in-match profile says its CPU per visit is spread over NNUE
# (~30%), legality (~15%), allocation (~8%), CUDA spin (~8%) -- no hot spot, so a big speedup must come from fewer
# evals per visit or more cores. Its value: m6e at 4000 visits (2x time) vs prod 800 on the 3 table seeds, paired vs
# m6e at 2000 (g13_m6e*). (m5e n4000 was +0.062 on one seed.)
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for v in "9601|g13_m6e" "10011|g13_m6e_s2" "10021|g13_m6e_s3"; do
  IFS='|' read -r sd ref <<< "$v"; tag=g23_m6e4k_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m6e/n8.bin:$G" \
    --b "$Q" --n1 4000 --n1-b 800 --pairs 32 --threads 24 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) night20 m6e 4000 visits seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs m6e 2000: $(pd $ref $tag)" >> $R
done
echo "$(date +%H:%M) night20 done" >> $R
