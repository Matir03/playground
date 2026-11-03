#!/bin/bash
# Tempered tier-1 path prior (user 2026-11-03: proper t1 priors need a temperature over the t2 prior; tier 2 = qprp2
# unchanged). t1prior.py: best-fit T 8-12, untempered (T=1) path prior lost to uniform 0.573 before. A = qprp2 with the
# lattice-path prior at T (no vprior), B = qprp2 vprior=100 (production), 800 visits each, 64 games per seed.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.lpt
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for T in 8 3; do
  A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+lpt=$T:$G"
  for sd in 9601 10011; do
    tag=g71_lpt${T}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 800 --pairs 32 --threads 32 --seed $sd \
      --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night67 qprp2 path prior lpt=$T vs qprp2 vprior100, 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
  done
done
echo "$(date +%H:%M) night67 done" >> $R
