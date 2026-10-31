#!/bin/bash
# Walk exploration vs best-of-k saturation (2026-10-31 04:40): m4e's energy-prior walk at guide c 3 / 10, and value-only P
# (tau 0.03) for comparison; 20 deep positions, k 1024.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; PY=python/.venv/bin/python; BIN=$O/minions-engine.energy
for c in 3 10 30; do
  out=$O/q_m4e_c$c.jsonl
  [ -s $out ] || $BIN rw-value --positions $D/deep/positions.bin --net $D/nets/gen1356 --count 20 --k 1024 --secs 60 --threads 4 \
    --guide-tau 0.03 --guide-c $c --nnue8 $O/m4e/n8.bin > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) walk m4e c=$c best-of-k: $($PY $S/rw_quality.py $out $D/deep/run32k/trees | sed -n 3,8p | awk '{printf "k%s %s  ", $1, $2}')" >> $O/results.txt
done
