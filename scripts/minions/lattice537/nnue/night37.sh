#!/bin/bash
# Exploration, round 2 (2026-11-02): serial with c1 0.75 LOST (-0.065 vs c1 1.5) -> more exploration? Collided descents in
# det no-vl leave their widenings behind (extra breadth). Arms: serial c1 3, vl16 c1 3, vl16 c1 0.75.
# lower c1 (default 1.5): serial c1 0.75 / 0.5, vl16 c1 0.75. m6e 2000 vs prod 800, 3 seeds, paired vs det no-vl
# (g30_vlk2) and serial c1 1.5 (g38_inf1).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"

pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for arm in "sc3|inf=1,c1=3" "v16c3|c1=3" "v16c075|c1=0.75"; do
  IFS='|' read -r name extra <<< "$arm"
  for sd in 9601 10011 10021; do
    tag=g40_${name}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,$extra@$O/m6e/n8.bin:$G" \
      --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night37 $name ($extra) seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs det no-vl: $(pd g30_vlk2_$sd $tag) | vs serial c1 1.5: $(pd g38_inf1_$sd $tag) | $(python3 $S/nnue/rows_per_batch.py $O/$tag.jsonl)" >> $R
  done
done
echo "$(date +%H:%M) night37 done" >> $R
