#!/bin/bash
# Per-search parallelism vs strength (2026-11-02): every way of spreading 16 in-flight descents (virtual loss, pi-bar,
# Thompson, root-only sampling) costs ~0.1-0.2 vs deterministic no-vl, whose descents collide (~420 sequential batches
# per search vs ~100). The cheap player's own in-flight (inf=, prod stays at 16): virtual loss at inf 1 (serial) and 4,
# m6e 2000 vs prod 800, 3 seeds, paired vs det no-vl (g30_vlk2) and vl at 16 (g29_n2000). If strength rises as inf
# falls, big batches must come from many games x low in-flight (cross-game batching), not wide per-search waves.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.inf
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for k in 1 4; do
  for sd in 9601 10011 10021; do
    tag=g38_inf${k}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,inf=$k@$O/m6e/n8.bin:$G" \
      --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night35 vl inf=$k seed $sd (m6e 2000 vs prod 800 at 16): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs det no-vl: $(pd g30_vlk2_$sd $tag) | vs vl inf16: $(pd g29_n2000_$sd $tag) | $(python3 $S/nnue/rows_per_batch.py $O/$tag.jsonl)" >> $R
  done
done
echo "$(date +%H:%M) night35 done" >> $R
