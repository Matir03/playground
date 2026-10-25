#!/bin/bash
# Kid training from node targets (2026-10-25, the user's design): every harvested node target also trains the
# matching kid output at each of the node's parents: explicit ones (expanded lattice nodes, --harvest-kid-turns 1 =
# the node rule exactly) and implicit ones (the node minus any one commitment, reached and prepared for the purpose,
# --harvest-implicit; kid-only records), kid visits 0 (no prior targets). The large trees must cover "deviant" lattice
# nodes, so base moves take a uniformly random choice 25% of the time (--step-uniform-frac 0.25, on top of the
# temp-1 + Dirichlet pick); the status line counts base moves off the top choice.
#   g4: 40-min base-mode gen from gen1365 with both.
#   K = window + g4 (node + kid targets), N = the same with --t2h-drop-kids (node targets only); ~134 steps, same seed.
#   K vs N 128 games, K vs gen1365 64, deep-tree value quality.
cd /home/matir/playground
while pgrep -x extend.sh > /dev/null || pgrep -x mse.sh > /dev/null || pgrep -x cdfparam.sh > /dev/null; do sleep 30; done
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/kidtgt; PY=python/.venv/bin/python; mkdir -p $O
R=$O/results.txt
WATCH=kidtgt.sh setsid nohup $S/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
P=$D/nets/gen1365
if [ ! -f $O/g4.done ]; then
  BIN=./target-ts2/release/minions-engine EXTRA="--harvest-kid-turns 1 --harvest-implicit --step-uniform-frac 0.25" $S/bigtree/smoke.sh $O/g4 2400 && touch $O/g4.done
  echo "$(date +%H:%M) g4: $(grep -E '^ *[0-9]+s: games' $O/g4.log | tail -1 | cut -c1-260)" >> $R
fi
WIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done)
read N NK < <($PY -c "
import sys, numpy as np; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,k=L.load_t2(sys.argv[1:], sub='t2,t2h'); _,kh=L.load_t2(sys.argv[-1:], sub='t2h'); print(len(r), int((kh['q']>=0).sum()))" $WIN $O/g4)
EP=$(python3 -c "print(134*512/($N*0.95))")
echo "records $N (harvested kid targets $NK), epochs $EP" >> $R
COMMON="--t1 $P/net.pt --t1-arch pos:96x8 --init $P/t2.pt --arch 96x6 --lr 3e-4 --seed 1372 --lview --t1-node --cdf --energy-weight 0.2 --energy-min-group-visits 800 --data $WIN $O/g4 --t2-sub t2,t2h --epochs $EP"
[ -f $O/K/meta.json ] || $PY python/minions_lattice_learner.py $COMMON --out $O/K > $O/K.train.log 2>&1
[ -f $O/N/meta.json ] || $PY python/minions_lattice_learner.py $COMMON --t2h-drop-kids --out $O/N > $O/N.train.log 2>&1
SP=pw=16/0.5:t1x=bp=inf:vprior=100:
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a $SP$2 --b $SP$3 --pairs $5 --n1 800 \
    --threads 32 --seed $4 --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log)" >> $R; touch $O/$1.done
}
m K_vs_N $O/K $O/N 3961 64
m K_vs_1365 $O/K $P 3962 32
for n in K N; do ln -sfn $(realpath $O/$n) $O/kt_$n; done
bash $S/deep/analysis/states_nets.sh $O/kt_K $O/kt_N
A=$D/deep/analysis
$PY $S/deep/analysis/vq.py $A/rs_gen1365.bin $A/rs_kt_K.bin $A/rs_kt_N.bin 2>/dev/null >> $R
echo "$(date +%H:%M) done" >> $R
