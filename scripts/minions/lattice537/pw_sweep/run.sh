#!/bin/bash
# Widening sweep (user, 2026-10-11): at each root budget N, the best c for
# k = ceil(c * N^0.5), from matches of c in {1, 4, 8} against c = 2 (gen 660
# both seats, equal visits, the champion's even openings, 32 pairs). Then
# k*(N) = c*(N) sqrt(N) fitted to c N^alpha (fit.py).
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/lattice537; O=$D/pw_sweep; N=$D/nets/gen660; BIN=$O/minions-engine
for n in 100 200 400 800 1600; do
  for c in 1 4 8; do
    l=n${n}_c${c}
    [ -f $O/$l.log ] && grep -q '^A score' $O/$l.log && continue
    $BIN steps-match --a "pw=$c/0.5:vprior=100:$N" --b "pw=2/0.5:vprior=100:$N" --pairs 32 --n1 $n --threads 16 \
      --seed $((n * 10 + c)) --openings $O/openings.bin > $O/$l.log 2>&1
    echo "$(date +%H:%M) n $n c $c vs c 2: $(grep '^A score' $O/$l.log || tail -1 $O/$l.log)" >> $O/results.txt
  done
done
echo "$(date +%H:%M) done" >> $O/results.txt
