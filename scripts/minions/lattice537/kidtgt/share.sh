#!/bin/bash
# Kid targets from node targets, rerun with the window kept dominant (2026-10-25): the first test (kidtgt.sh: K vs N
# 0.512) drew batches uniformly from 1.03M records, 71% of them kid-only implicit-parent records, so the window was
# ~14% of each batch. Same g4 data and recipe, but --t2h-share 0.25 (a quarter of each batch harvested records).
# K2 (node + kid targets) vs N2 (--t2h-drop-kids). Runs after the shrink chain.
cd /home/matir/playground
while pgrep -x chain.sh > /dev/null || pgrep -fx "/bin/bash scripts/minions/lattice537/shrink/run.sh" > /dev/null || pgrep -x cdfparam.sh > /dev/null; do sleep 30; done
WATCH=share.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/kidtgt; PY=python/.venv/bin/python; R=$O/results.txt
P=$D/nets/gen1365
WIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done)
N=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2,t2h'); print(len(r))" $WIN $O/g4)
EP=$(python3 -c "print(134*512/($N*0.95))")  # 134 steps (the learner's steps = epochs * train records / batch), as the first test
COMMON="--t1 $P/net.pt --t1-arch pos:96x8 --init $P/t2.pt --arch 96x6 --lr 3e-4 --seed 1373 --lview --t1-node --cdf --energy-weight 0.2 --energy-min-group-visits 800 --data $WIN $O/g4 --t2-sub t2,t2h --t2h-share 0.25"
echo "$(date +%H:%M) share run: $N records, epochs arg $EP (134 steps)" >> $R
[ -f $O/K2/meta.json ] || $PY python/minions_lattice_learner.py $COMMON --epochs $EP --out $O/K2 > $O/K2.train.log 2>&1
[ -f $O/N2/meta.json ] || $PY python/minions_lattice_learner.py $COMMON --epochs $EP --t2h-drop-kids --out $O/N2 > $O/N2.train.log 2>&1
grep -h "t2h share\|^step 1[0-9]*/" $O/K2.train.log | head -3 >> $R
SP=pw=16/0.5:t1x=bp=inf:vprior=100:
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a $SP$2 --b $SP$3 --pairs $5 --n1 800 \
    --threads 32 --seed $4 --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log)" >> $R; touch $O/$1.done
}
m K2_vs_N2 $O/K2 $O/N2 3971 64
m K2_vs_1365 $O/K2 $P 3972 32
echo "$(date +%H:%M) share done" >> $R
