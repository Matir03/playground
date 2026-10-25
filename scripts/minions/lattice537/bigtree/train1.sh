#!/bin/bash
# Large-tree plan, first training test (2026-10-24): from gen1365, equal steps (~134, the cycle's 0.5 epoch of
# its window), three variants: C = the cycle's recipe on the window 1358-1365 (control); V = base-mode data
# only (bigtree/g1: t2 base-path + t2h harvested), value/CDF only (no prior, no energy), tier-2 priors from kid
# values (tau 0.1); M = window + g1 with V's losses. Then each plays gen1365 (64 games, gate settings).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/bigtree/train1; PY=python/.venv/bin/python
mkdir -p $O
while ps -eo args | grep -q "^./target-ts/release/minions-engine lattice-gen --out $D/bigtree/g1"; do sleep 20; done
P=$D/nets/gen1365
WIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done)
COMMON="--t1 $P/net.pt --t1-arch pos:96x8 --init $P/t2.pt --arch 96x6 --lr 3e-4 --seed 1366 --lview --t1-node --cdf"
STEPS=134
count() { $PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[2:], sub=sys.argv[1]); print(len(r))" "$@"; }
NV=$(count t2,t2h $D/bigtree/g1); NM=$(count t2,t2h $WIN $D/bigtree/g1)
EV=$(python3 -c "print($STEPS*512/($NV*0.95))"); EM=$(python3 -c "print($STEPS*512/($NM*0.95))")
echo "records: V $NV (epochs $EV), M $NM (epochs $EM)" >> $O/results.txt
t() {  # t <name> <args...>
  local n=$1; shift
  $PY python/minions_lattice_learner.py $COMMON --out $O/$n "$@" > $O/$n.train.log 2>&1 || { echo "$n: train failed" >> $O/results.txt; return 1; }
  echo "$n: $(grep -E '^holdout after' $O/$n.train.log | cut -c1-200)" >> $O/results.txt
}
t C --data $WIN --epochs 0.5 --energy-weight 0.2 --energy-min-group-visits 800
t V --data $D/bigtree/g1 --t2-sub t2,t2h --epochs $EV --prior-weight 0 --energy-weight 0 --value-prior-tau 0.1
t M --data $WIN $D/bigtree/g1 --t2-sub t2,t2h --epochs $EM --prior-weight 0 --energy-weight 0 --value-prior-tau 0.1
SP=pw=16/0.5:t1x=bp=inf:vprior=100:
m() {  # m <name> <seed>
  [ -d $O/$1 ] || return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a $SP$O/$1 --b $SP$P --pairs 32 \
    --n1 800 --threads 32 --seed $2 --opening-turns 2 --even-bid --game-log $O/m_$1.jsonl > $O/m_$1.log 2>&1
  echo "$1 vs gen1365: $(grep '^A score' $O/m_$1.log)" >> $O/results.txt
}
m V 3301; m M 3302; m C 3303
echo done >> $O/results.txt
