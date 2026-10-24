#!/bin/bash
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/lattice537; A=$D/avg_test/avg777_780
./target/release/minions-engine steps-match --a vprior=100:$A --b vprior=100:$D/nets/gen660 --pairs 64 --n1 100 --threads 16 --seed 780007 2>&1 | grep "^A score" | sed 's/^/avg(777m-780) vs 660: /' > $D/avg_test/result.txt
./target/release/minions-engine steps-match --a vprior=100:$A --b vprior=100:$D/nets/gen780 --pairs 64 --n1 100 --threads 16 --seed 780009 2>&1 | grep "^A score" | sed 's/^/avg(777m-780) vs raw 780: /' >> $D/avg_test/result.txt
./target/release/minions-engine steps-match --a vprior=100:$D/nets/gen780 --b vprior=100:$D/nets/gen660 --pairs 64 --n1 100 --threads 16 --seed 780007 2>&1 | grep "^A score" | sed 's/^/raw 780 vs 660: /' >> $D/avg_test/result.txt
echo done >> $D/avg_test/result.txt
