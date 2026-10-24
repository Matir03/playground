#!/bin/bash
# Order-free lattice vs a random variable order, same net (gen 660), search only.
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
N=data/models/minions/lattice537/nets/gen660; O=data/models/minions/lattice537/rorder_ab
$O/minions-engine steps-match --a vprior=100:$N --b rorder:vprior=100:$N --pairs 128 --n1 100 --threads 16 --seed 770101 > $O/n100.log 2>&1
$O/minions-engine steps-match --a vprior=100:$N --b rorder:vprior=100:$N --pairs 64 --n1 400 --threads 16 --seed 770401 > $O/n400.log 2>&1
echo done > $O/DONE
