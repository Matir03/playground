#!/bin/bash
# Narrower NNUE for tier-1 throughput (2026-11-03): NNUE (acc update + eval) is ~28% of cheap CPU per visit and m6e is
# l1 1024. Same recipe as m6e (energy rows 1-3, 3 epochs) at l1 512 and 256; then quiet CPU bench (rx1 fc1, 1 and 16
# threads, 200 positions) of each against m6e.
cd /home/matir/playground
while pgrep -x night61.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; R=$O/results.txt; PY=python/.venv/bin/python; S=scripts/minions/lattice537/nnue
T=$O/ceil_bench.test
for l in 512 256; do
  M=$O/m6e$l
  [ -f $M/n8.bin ] || { $PY $S/n8train.py --rows $O/rows_energy.bin $O/rows_energy2.bin $O/rows_energy3.bin --out $M --l1 $l --epochs 3 --batch 8192 \
    --lr 2e-3 --threads 8 --split-pos --energy 1.0 > $M.log 2>&1; $O/minions-engine.energy n8-check --net $M/n8.bin --cases $M/parity.jsonl >> $M.log 2>&1; }
  echo "$(date +%H:%M) n8narrow m6e$l: $(grep '^step' $M.log | tail -1 | cut -d'|' -f2-) | $(tail -1 $M.log)" >> $R
done
for net in m6e m6e512 m6e256; do
  for thr in 1 16; do
    n=$([ $thr = 1 ] && echo 8 || echo 200)
    r=$(CHEAP_NET=$O/$net/n8.bin CEIL_POS=$O/game_pool3.bin CEIL_THREADS=$thr CEIL_N=$n CEIL_OPTS="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,rx=1,fc=1" \
      timeout 900 $T --ignored --nocapture t1_cpu_ceiling 2>&1)
    echo "$(date +%H:%M) n8narrow bench $net threads $thr: $(echo "$r" | grep 't1 ceiling' | sed 's/.*opts [^:]*: //' | cut -c1-140) | $(echo "$r" | grep 'per visit (thread' | cut -c1-160)" >> $R
  done
done
echo "$(date +%H:%M) n8narrow done" >> $R
