#!/bin/bash
# Energy targets experiment (2026-10-07): cq vs value targets, energy as tier-1 prior.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537
v2() { local f=$(ls $1/t1e/chunk_*.bin 2>/dev/null | head -1); [ -n "$f" ] && [ "$(od -An -tu4 -j12 -N4 $f | tr -d ' ')" = 276 ]; }
while true; do
  gens=""; for g in $(ls $D/data | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do [ -f $D/data/gen$g/DONE ] && v2 $D/data/gen$g && gens="$gens $g"; done
  set -- $gens; [ $# -ge 4 ] && break; sleep 60
done
data=""; for g in $(echo $gens | tr ' ' '\n' | tail -4); do data="$data $D/data/gen$g"; done
c=$(cat $D/champion); echo "data:$data champion $c"
for tgt in cq value; do
  python/.venv/bin/python python/minions_lattice_learner.py --data $data --lview --t1-node --energy-weight 1.0 --energy-target $tgt \
    --t1 $D/nets/gen$c/net.pt --t1-arch pos:64x6 --init $D/nets/gen$c/t2.pt --arch 64x4 --out $D/nets/e_$tgt --epochs 2 --lr 1e-3 --seed 77 > $D/nets/e_$tgt.train.log 2>&1
  echo "$tgt: $(grep '^holdout after' $D/nets/e_$tgt.train.log | grep -o '"energy[_a-z]*": [0-9.]*' | tr '\n' ' ')"
  echo "$tgt before: $(grep '^holdout before' $D/nets/e_$tgt.train.log | grep -o '"energy[_a-z]*": [0-9.]*' | tr '\n' ' ')"
  timeout 1800 ./target/release/minions-engine steps-match --a energy:$D/nets/e_$tgt --b $D/nets/e_$tgt --pairs 32 --n1 100 --threads 16 --seed 7071 2>&1 | grep -E "A score|Error" | sed "s/^/$tgt energy prior vs path prior: /"
done
echo done
