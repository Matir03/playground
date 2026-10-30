#!/bin/bash
# How often do tier-1 widenings repeat a known turn (production self-play settings, gen1365), with and without
# inhibition? 150 s lattice-gen each, ABBA.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/inh; R=$O/results.txt
GF="--workers 16 --games 4 --inflight 16 --ramp-secs 30 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.5 --reuse-level 2"
run() {  # run <tag> <extra>
  rm -rf "${O:?}/rep_$1"; cp $D/openings.bin $O/rep_$1.pool.bin
  $O/minions-engine lattice-gen --out $O/rep_$1 --onnx $D/nets/gen1365 --secs 150 --start-turn-mean 10 --seed 4711 --pool $O/rep_$1.pool.bin \
    --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 $GF $2 > $O/rep_$1.log 2>&1
  echo "$(date +%H:%M) repeats $1: $(grep -E '^ *[0-9]+s: games' $O/rep_$1.log | tail -1 | grep -oE 'turns [0-9]+|widening descents [0-9]+ \([0-9.]+% repeats\)' | tr '\n' ' ')" >> $R
  rm -rf "${O:?}/rep_$1"
}
run plainA ""; run inhA "--t2-inhibit"; run inhB "--t2-inhibit"; run plainB ""
