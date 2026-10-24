#!/bin/bash
# Tier-1 prior A/B on gen 660: energy prior (temp 1) vs near-uniform (vprior=100).
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
N=data/models/minions/lattice537/nets/gen660; O=data/models/minions/lattice537/prior_ab
./target/release/minions-engine steps-match --a energy:$N --b vprior=100:$N --pairs 128 --n1 100 --threads 16 --seed 660101 > $O/energy_n100.log 2>&1
./target/release/minions-engine steps-match --a energy:$N --b vprior=100:$N --pairs 64 --n1 400 --threads 16 --seed 660401 > $O/energy_n400.log 2>&1
echo done > $O/DONE
