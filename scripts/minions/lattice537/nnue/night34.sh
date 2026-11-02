#!/bin/bash
# Stochastic selection, round 5 (2026-11-02): sample at the ROOT only (sdepth=1; own values, stau). Round 4 still built
# 11.7k t1 nodes (fresh subtrees each widen ~16). Arms: pi-bar later descents, Thompson later descents, pi-bar all.
# prior's temperature over the turns' own (NNUE/GPU) values. sel=3 (pi-bar for a wave's later descents) with stau
# 0.03 / 0.1, then sel=4 (Thompson, later descents). m6e 2000 vs prod 800, in-flight 16, no vl, 3 seeds, paired vs
# deterministic no-vl (g30_vlk2) and vl (g29_n2000); rows per batch from the game logs.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.sel5
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for arm in "s3d1|sel=3,stau=0.03,sdepth=1" "s4d1|sel=4,stau=1,sdepth=1" "s1d1|sel=1,stau=0.03,sdepth=1"; do
  IFS='|' read -r name extra <<< "$arm"
  for sd in 9601 10011 10021; do
    tag=g37_${name}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,vlk=2,$extra@$O/m6e/n8.bin:$G" \
      --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night34 $name ($extra) seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs det no-vl: $(pd g30_vlk2_$sd $tag) | vs vl: $(pd g29_n2000_$sd $tag) | $(python3 $S/nnue/rows_per_batch.py $O/$tag.jsonl)" >> $R
  done
done
echo "$(date +%H:%M) night34 done" >> $R
