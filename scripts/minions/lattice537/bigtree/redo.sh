#!/bin/bash
# Redo of the large-tree training test with lattice-view records (2026-10-24 evening): quick 3-min check that
# gen1365 reproduces its own values on the new records (stage-2 node corr >= 0.6), then g1b (40 min,
# --harvest-turn-min 16, --harvest-min 400), V/M retrained (C from train1 stays valid), matches + deep-tree vq.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; B=$D/bigtree; O=$B/train2; PY=python/.venv/bin/python
P=$D/nets/gen1365
mkdir -p $O
dump() {  # dump <data dir> <sub> <out npz>
  $PY python/minions_lattice_learner.py --data $1 --t2-sub $2 --t1 $P/net.pt --t1-arch pos:96x8 --init $P/t2.pt --arch 96x6 \
    --lview --t1-node --out $O/tmpnet --dump-preds $3 > $3.log 2>&1
}
BIN=./target-ts2/release/minions-engine scripts/minions/lattice537/bigtree/smoke.sh $B/check2 180
dump $B/check2 t2h $B/check2.preds.npz
CORR=$($PY -c "
import numpy as np; z=np.load('$B/check2.preds.npz'); m=(z['stage']==2)&(z['q']>=0)
print('%.3f' % np.corrcoef(z['q'][m], z['nv'][m])[0,1] if m.sum() > 50 else 'nan')")
echo "check2: stage-2 node corr $CORR" >> $O/results.txt
$PY -c "import sys; c=float('$CORR'); sys.exit(0 if c >= 0.6 else 1)" || { echo "check failed: stop" >> $O/results.txt; exit 1; }
BIN=./target-ts2/release/minions-engine scripts/minions/lattice537/bigtree/smoke.sh $B/g1b 2400
grep -E "^ *[0-9]+s: games" $B/g1b.log | tail -1 | cut -c1-160 >> $O/results.txt
dump $B/g1b t2,t2h $O/g1b.preds.npz
WIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done)
COMMON="--t1 $P/net.pt --t1-arch pos:96x8 --init $P/t2.pt --arch 96x6 --lr 3e-4 --seed 1366 --lview --t1-node --cdf"
count() { $PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[2:], sub=sys.argv[1]); print(len(r))" "$@"; }
NV=$(count t2,t2h $B/g1b); NM=$(count t2,t2h $WIN $B/g1b)
EV=$(python3 -c "print(134*512/($NV*0.95))"); EM=$(python3 -c "print(134*512/($NM*0.95))")
echo "records: V $NV (epochs $EV), M $NM (epochs $EM)" >> $O/results.txt
t() {
  local n=$1; shift
  $PY python/minions_lattice_learner.py $COMMON --out $O/$n "$@" > $O/$n.train.log 2>&1 || { echo "$n: train failed" >> $O/results.txt; return 1; }
  echo "$n: $(grep -E '^holdout (before|after)' $O/$n.train.log | cut -c1-140 | tr '\n' ' ')" >> $O/results.txt
}
t V --data $B/g1b --t2-sub t2,t2h --epochs $EV --prior-weight 0 --energy-weight 0 --value-prior-tau 0.1
t M --data $WIN $B/g1b --t2-sub t2,t2h --epochs $EM --prior-weight 0 --energy-weight 0 --value-prior-tau 0.1
SP=pw=16/0.5:t1x=bp=inf:vprior=100:
m() {
  [ -d $O/$1 ] || return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a $SP$O/$1 --b $SP$P --pairs 32 \
    --n1 800 --threads 32 --seed $2 --opening-turns 2 --even-bid --game-log $O/m_$1.jsonl > $O/m_$1.log 2>&1
  echo "$1 vs gen1365: $(grep '^A score' $O/m_$1.log)" >> $O/results.txt
}
m V 3401; m M 3402
for n in V M; do ln -sfn $(realpath $O/$n) $O/bt2_$n; done
bash $S/deep/analysis/states_nets.sh $O/bt2_V $O/bt2_M
A=$D/deep/analysis
$PY $S/deep/analysis/vq.py $A/rs_gen1365.bin $A/rs_bt1_C.bin $A/rs_bt2_V.bin $A/rs_bt2_M.bin 2>/dev/null >> $O/results.txt
echo done >> $O/results.txt
