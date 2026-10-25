#!/bin/bash
# BCE vs MSE value losses (2026-10-25, user: switch to MSE if neutral or better). Two nets from gen1365 on the cycle
# window gen1358-1365 with the cycle's recipe (~134 steps, same seed); the only difference is --value-loss (MSE
# scaled 2.5x so mid-range gradients match BCE; see vloss). Head to head 128 games + deep-tree value quality.
cd /home/matir/playground
while pgrep -x extend.sh > /dev/null; do sleep 30; done
WATCH=mse.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/mse; PY=python/.venv/bin/python; mkdir -p $O
P=$D/nets/gen1365
WIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done)
N=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2'); print(len(r))" $WIN)
EP=$(python3 -c "print(134*512/($N*0.95))")
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4"
for l in bce mse; do
  [ -f $O/$l/meta.json ] && continue
  $PY python/minions_lattice_learner.py --data $WIN --t1 $P/net.pt --init $P/t2.pt --out $O/$l --epochs $EP --seed 1371 \
    --value-loss $l $LEARN > $O/$l.train.log 2>&1 || echo "$l: train failed" >> $O/results.txt
done
echo "$(date +%H:%M) trained bce/mse on $N records, epochs $EP" >> $O/results.txt
if [ ! -f $O/m.done ]; then
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a pw=16/0.5:t1x=bp=inf:vprior=100:$O/mse \
    --b pw=16/0.5:t1x=bp=inf:vprior=100:$O/bce --pairs 64 --n1 800 --threads 32 --seed 3951 --opening-turns 2 --even-bid \
    --game-log $O/m.jsonl > $O/m.log 2>&1
  echo "$(date +%H:%M) mse_vs_bce: $(grep '^A score' $O/m.log)" >> $O/results.txt; touch $O/m.done
fi
for n in bce mse; do ln -sfn $(realpath $O/$n) $O/vl_$n; done
bash $S/deep/analysis/states_nets.sh $O/vl_bce $O/vl_mse
A=$D/deep/analysis
$PY $S/deep/analysis/vq.py $A/rs_gen1365.bin $A/rs_vl_bce.bin $A/rs_vl_mse.bin 2>/dev/null >> $O/results.txt
echo "$(date +%H:%M) done" >> $O/results.txt
