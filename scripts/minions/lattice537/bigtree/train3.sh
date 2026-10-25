#!/bin/bash
# Kid-floor training test (2026-10-24 night): g2 = 40-min base-mode gen with --kid-floor 32 (t2h node-only, t2k
# equal-budget kids); from gen1365 at ~134 steps: V2 = g2 only (t2h nodes + t2k listwise kids), M2 = window + g2
# with the same losses (window kids keep their sink-return targets); no prior/energy loss, kid-value priors tau 0.1.
# Then matches vs gen1365, deep-tree vq, and V2's kid ranking on gen1365's cycle records (V scored 0.622, 1365 0.669).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; B=$D/bigtree; O=$B/train3; PY=python/.venv/bin/python
P=$D/nets/gen1365
mkdir -p $O
BIN=./target-ts2/release/minions-engine EXTRA="--kid-floor 32" $S/bigtree/smoke.sh $B/g2 2400
grep -E "^ *[0-9]+s: games" $B/g2.log | tail -1 | cut -c1-260 >> $O/results.txt
WIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done)
COMMON="--t1 $P/net.pt --t1-arch pos:96x8 --init $P/t2.pt --arch 96x6 --lr 3e-4 --seed 1366 --lview --t1-node --cdf --prior-weight 0 --energy-weight 0 --value-prior-tau 0.1 --kid-rank-sub t2k"
count() { $PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[2:], sub=sys.argv[1]); print(len(r))" "$@"; }
NV=$(count t2h $B/g2); NM=$(count t2,t2h $WIN $B/g2)
EV=$(python3 -c "print(134*512/($NV*0.95))"); EM=$(python3 -c "print(134*512/($NM*0.95))")
echo "records: V2 $NV (epochs $EV), M2 $NM (epochs $EM)" >> $O/results.txt
t() {
  local n=$1; shift
  $PY python/minions_lattice_learner.py $COMMON --out $O/$n "$@" > $O/$n.train.log 2>&1 || { echo "$n: train failed" >> $O/results.txt; return 1; }
  echo "$n: $(grep -E '^holdout (before|after)' $O/$n.train.log | grep -o '"kid_rank": [0-9.]*\|"node": [0-9.]*\|"value": [0-9.]*' | tr '\n' ' ')" >> $O/results.txt
}
t V2 --data $B/g2 --t2-sub t2h --epochs $EV
t M2 --data $WIN $B/g2 --t2-sub t2,t2h --epochs $EM
SP=pw=16/0.5:t1x=bp=inf:vprior=100:
m() {
  [ -d $O/$1 ] || return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a $SP$O/$1 --b $SP$P --pairs 32 \
    --n1 800 --threads 32 --seed $2 --opening-turns 2 --even-bid --game-log $O/m_$1.jsonl > $O/m_$1.log 2>&1
  echo "$1 vs gen1365: $(grep '^A score' $O/m_$1.log)" >> $O/results.txt
}
m V2 3601; m M2 3602
for n in V2 M2; do ln -sfn $(realpath $O/$n) $O/bt3_$n; done
bash $S/deep/analysis/states_nets.sh $O/bt3_V2 $O/bt3_M2
A=$D/deep/analysis
$PY $S/deep/analysis/vq.py $A/rs_gen1365.bin $A/rs_bt3_V2.bin $A/rs_bt3_M2.bin 2>/dev/null >> $O/results.txt
$PY python/minions_lattice_learner.py --data $D/data/gen1365 --t2-sub t2 --t1 $O/V2/net.pt --t1-arch pos:96x8 --init $O/V2/t2.pt --arch 96x6 \
  --lview --t1-node --out $O/tmpnet --dump-preds $O/kids_V2.npz > /dev/null 2>&1
$PY - >> $O/results.txt 2>/dev/null <<'PYEOF'
import sys, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0,'python'); import minions_lattice_learner as L
D='data/models/minions/lattice537'
_,k=L.load_t2([f'{D}/data/gen1365'],sub='t2')
z=np.load(f'{D}/bigtree/train3/kids_V2.npz'); nk=z['nkids'].astype(int); rec=np.repeat(np.arange(len(nk)),nk)
kq,kv=z['kq'],z['kv']; g=rec*64+k['cell']; ok=kq>=0
gg=g[ok]; o=np.argsort(gg,kind='stable'); gs=gg[o]; a=kq[ok][o]; b=kv[ok][o]
br=np.flatnonzero(np.diff(gs))+1; rs=[]; top=[]
for x,y in zip(np.split(a,br),np.split(b,br)):
    if len(x)>=3 and x.std()>0 and y.std()>0: rs.append(spearmanr(x,y)[0]); top.append(x[np.argmax(y)]==x.max())
print(f'V2 kids on gen1365 cycle records: within-cell Spearman {np.nanmean(rs):.3f}, top-1 {np.mean(top):.3f} (gen1365 0.669/0.798, V 0.622/0.749)')
PYEOF
echo done >> $O/results.txt
