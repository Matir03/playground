#!/bin/bash
# Clean test of large-tree NODE targets (2026-10-25): g3 = 40-min base-mode gen (production search: pw16, max backup;
# harvest >= 400 visits, value = max over turns with >= 16 visits; harvested records carry node values only -- no kid
# targets, no kid visits). From gen1365 at ~134 steps with the cycle's own losses (prior, energy 0.2, cdf; window kids
# and priors as always): M3 = window + g3 harvest with >= 8 turns behind each value (cover1/cover2: such targets
# agree with the net whatever the backup below the root), M3a = the same without the filter. C (window only) = 0.453.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; B=$D/bigtree; O=$B/train4; PY=python/.venv/bin/python
P=$D/nets/gen1365
mkdir -p $O
$S/bigtree/smoke.sh $B/g3 2400
grep -E "^ *[0-9]+s: games" $B/g3.log | tail -1 | cut -c1-200 >> $O/results.txt
WIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done)
COMMON="--t1 $P/net.pt --t1-arch pos:96x8 --init $P/t2.pt --arch 96x6 --lr 3e-4 --seed 1366 --lview --t1-node --cdf --energy-weight 0.2 --energy-min-group-visits 800"
count() { $PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[3:], sub=sys.argv[1], min_turns=int(sys.argv[2])); print(len(r))" "$@"; }
N8=$(count t2,t2h 8 $WIN $B/g3); N0=$(count t2,t2h 0 $WIN $B/g3)
E8=$(python3 -c "print(134*512/($N8*0.95))"); E0=$(python3 -c "print(134*512/($N0*0.95))")
echo "records: M3 $N8 (epochs $E8), M3a $N0 (epochs $E0)" >> $O/results.txt
t() {
  local n=$1; shift
  $PY python/minions_lattice_learner.py $COMMON --out $O/$n "$@" > $O/$n.train.log 2>&1 || { echo "$n: train failed" >> $O/results.txt; return 1; }
  echo "$n: $(grep -E '^holdout (before|after)' $O/$n.train.log | grep -o '"prior": [0-9.]*\|"node": [0-9.]*\|"value": [0-9.]*' | tr '\n' ' ')" >> $O/results.txt
}
t M3 --data $WIN $B/g3 --t2-sub t2,t2h --t2h-min-turns 8 --epochs $E8
t M3a --data $WIN $B/g3 --t2-sub t2,t2h --epochs $E0
SP=pw=16/0.5:t1x=bp=inf:vprior=100:
m() {
  [ -d $O/$1 ] || return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a $SP$O/$1 --b $SP$P --pairs 32 \
    --n1 800 --threads 32 --seed $2 --opening-turns 2 --even-bid --game-log $O/m_$1.jsonl > $O/m_$1.log 2>&1
  echo "$1 vs gen1365: $(grep '^A score' $O/m_$1.log)" >> $O/results.txt
}
m M3 3701; m M3a 3702
for n in M3 M3a; do ln -sfn $(realpath $O/$n) $O/bt4_$n; done
bash $S/deep/analysis/states_nets.sh $O/bt4_M3 $O/bt4_M3a
A=$D/deep/analysis
$PY $S/deep/analysis/vq.py $A/rs_gen1365.bin $A/rs_bt1_C.bin $A/rs_bt4_M3.bin $A/rs_bt4_M3a.bin 2>/dev/null >> $O/results.txt
echo done >> $O/results.txt
