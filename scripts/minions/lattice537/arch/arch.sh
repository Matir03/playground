#!/bin/bash
# BatchNorm and global pooling (2026-10-27, user). From gen1365, on the control chain's last window (c9..c16) unless noted;
# held-out losses on unseen bn8; matches with the qprp2 search, 128 balanced-opening games.
#  BN (one chain step, 134 steps):
#   J0  the chain's recipe (BN re-estimated over 200 batches of the training records)
#   J1  BN frozen (gen1365's statistics kept)
#   J2  BN re-estimated with tier-2 batches from t2b/ (lattice nodes self-play search expanded)
#   A1  P0 (tier-2 only, c15+c16, frozen trunk) but BN re-estimated     -- is P0's gain its frozen BN?
#   A2  P0 with the trunk trained too (tier-1 weight 0, BN frozen)      -- or its frozen trunk?
#  Global pooling (zero-initialized, so it starts as gen1365; 4 chain steps = 536 steps to let it learn):
#   G   J0's recipe + --gpool, 536 steps;   J0L  J0's recipe, 536 steps
cd /home/matir/playground
while pgrep -x t2fb2.sh > /dev/null || pgrep -x t2q.sh > /dev/null || pgrep -x t2fb.sh > /dev/null || pgrep -x vsmoke.sh > /dev/null \
  || pgrep -x ktest.sh > /dev/null; do sleep 30; done
WATCH=arch.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/arch; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
PY=python/.venv/bin/python; A=$D/chainexp
log() { echo "$(date +%H:%M) $*" >> $R; }
W=$(for k in $(seq 9 16); do echo -n "$A/data/c$k "; done); P0DATA="$A/data/c15 $A/data/c16"
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4"
P0L="$LEARN --value-loss bce --energy-recal-batch 8 --freeze-trunk --t1-weight 0"
train() {  # train <name> <steps> <sub> "<data>" <flags...>
  local name=$1 steps=$2 sub=$3 data=$4; shift 4
  [ -f $O/$name/meta.json ] && return
  local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[2:], sub=sys.argv[1]); print(len(r))" $sub $data); local ep=$(python3 -c "print($steps*512/($n*0.95))")
  $PY python/minions_lattice_learner.py --data $data --t2-sub $sub --t1 $G/net.pt --init $G/t2.pt --out $O/$name.tmp --epochs $ep \
    --seed 8301 "$@" > $O/$name.train.log 2>&1 && mv $O/$name.tmp $O/$name
  log "train $name ($*): exit $? ($n records, $steps steps)"
  ( CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $A/data/bn8 --t1 $O/$name/net.pt --init $O/$name/t2.pt \
      --out $O/$name.holdout --epochs 0.0001 --seed 1 --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf \
      --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 > $O/$name.holdout.log 2>&1
    log "holdout $name on bn8: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node','t1_root_bce_excess')))" $O/$name.holdout/meta.json 2>&1 | tail -1)" ) < /dev/null > /dev/null 2>&1 &
}
train J0 134 t2,t2h "$W" $LEARN
train J1 134 t2,t2h "$W" $LEARN --freeze-bn --bn-recal 0
train J2 134 t2,t2h "$W" $LEARN --bn-recal-sub t2b
train A1 134 t2,t2h "$P0DATA" $P0L
train A2 134 t2,t2h "$P0DATA" $LEARN --value-loss bce --energy-recal-batch 8 --t1-weight 0 --freeze-bn --bn-recal 0
train G 536 t2,t2h "$W" $LEARN --gpool
train J0L 536 t2,t2h "$W" $LEARN
OPEN="--openings $D/openings_even256.bin --even-bid"; QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100"
match() {  # name a b seed
  [ -f $O/$1.done ] && return
  [ -f $2/meta.json ] && [ -f $3/meta.json ] || { log "$1: missing net"; return; }
  python3 $S/chunked_match.py $BIN steps-match --a "$QP:$2" --b "$QP:$3" --pairs 64 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)"
}
# TensorRT must take the pooling ops: a 2-pair smoke first.
$BIN steps-match --a "$QP:$O/G" --b "$QP:$O/J0L" --pairs 2 --n1 100 --threads 4 --seed 1 $OPEN > $O/G.smoke.log 2>&1
log "G smoke: $(grep '^A score' $O/G.smoke.log || tail -2 $O/G.smoke.log)"
match J0_vs_1365 $O/J0 $G 6301
match J1_vs_J0 $O/J1 $O/J0 6302
match J2_vs_J0 $O/J2 $O/J0 6303
match A1_vs_P0 $O/A1 $D/xchain2/pscreen/P0 6304
match A2_vs_P0 $O/A2 $D/xchain2/pscreen/P0 6305
match G_vs_J0L $O/G $O/J0L 6306
wait $(jobs -p | grep -v "^$(pgrep -n -x keepdisplay.sh)$") 2>/dev/null  # NOT a bare wait (keepdisplay waits for us)
log "arch done"
