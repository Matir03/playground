#!/bin/bash
# Normalization without batch statistics, KataGo's way (2026-10-28, user; overnight: re-estimating BN on the training
# records cost ~0.08 and frozen BN won, so test nets that have no batch statistics to get wrong). Students distilled
# FROM SCRATCH from gen1365 exactly like vit.sh's R (ResNet pos:96x8 + tier 2 96x6, BN, 6000 steps on c1-c16):
#   S  fixscale  pre-activation blocks, per-channel affine norms, fixed 1/sqrt(i+1) on block i's first norm
#   O  onenorm   fixscale with one BatchNorm at each trunk's end (KataGo's fixscaleonenorm), re-estimated on t2b
#   F  fixup     affine norms, first conv x 1/sqrt(blocks), second conv zero at init
# Baseline Rb = R with its BN re-estimated on t2b (search-expanded nodes; J2 showed that is as good as frozen BN).
# Each: bn8 holdout, then 128 balanced games vs Rb (qprp2). Also Rb vs R (the recal choice on a from-scratch net).
cd /home/matir/playground
while pgrep -x vit.sh > /dev/null || pgrep -x vitT.sh > /dev/null || pgrep -x vord.sh > /dev/null || pgrep -x t2r.sh > /dev/null || pgrep -x vfull.sh > /dev/null || pgrep -x sweep.sh > /dev/null || pgrep -x vpol.sh > /dev/null || pgrep -x vkth.sh > /dev/null || pgrep -x vkthb.sh > /dev/null || pgrep -x vspeed.sh > /dev/null; do sleep 30; done
WATCH=vnorm.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/norm; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
PY=python/.venv/bin/python; A=$D/chainexp; RN=$D/vit/R
log() { echo "$(date +%H:%M) $*" >> $R; }
[ -f $RN/meta.json ] || { log "no R student ($RN)"; exit 1; }
CW=$(for k in $(seq 1 16); do [ -d $A/data/c$k ] && echo -n "$A/data/c$k "; done)
STEPS=${STEPS:-6000}
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4"
holdout() {  # holdout <name>
  CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $A/data/bn8 --t1-arch pos:96x8 --arch 96x6 --t1 $O/$1/net.pt --init $O/$1/t2.pt \
    --out $O/$1.holdout --epochs 0.0001 --seed 1 --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf \
    --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 > $O/$1.holdout.log 2>&1
  log "holdout $1 on bn8: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node','t1_root_bce_excess')))" $O/$1.holdout/meta.json 2>&1 | tail -1)"
}
OPEN="--openings $D/openings_even256.bin --even-bid"; QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100"
match() {  # name a b seed
  [ -f $O/$1.done ] && return
  [ -f $2/meta.json ] && [ -f $3/meta.json ] || { log "$1: missing net"; return; }
  python3 $S/chunked_match.py $BIN steps-match --a "$QP:$2" --b "$QP:$3" --pairs 64 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)"
}
# Rb: R's BN re-estimated on t2b (no weight change: lr ~0).
if [ ! -f $O/Rb/meta.json ]; then
  $PY python/minions_lattice_learner.py --data $CW --t2-sub t2,t2h --t1 $RN/net.pt --init $RN/t2.pt --out $O/Rb.tmp --epochs 0.0001 --seed 1 \
    $LEARN --lr 1e-12 --bn-recal 200 --bn-recal-sub t2b > $O/Rb.log 2>&1 && mv $O/Rb.tmp $O/Rb
  log "Rb (R, BN re-estimated on t2b): exit $?"
  holdout Rb
fi
match Rb_vs_R $O/Rb $RN 6501
distill() {  # distill <name> <norm> [extra]
  local name=$1
  # A learner already on this run (2026-10-29: killing this script orphaned its learners): wait for it, then adopt
  # its finished output (meta.json and no checkpoint left) instead of training again.
  while pgrep -f "out $O/$name.tmp " > /dev/null; do sleep 60; done
  if [ ! -f $O/$name/meta.json ] && [ -f $O/$name.tmp/meta.json ] && [ ! -f $O/$name.tmp/ckpt.pt ]; then
    mv $O/$name.tmp $O/$name && log "adopted $name from an orphaned learner's finished output"
    holdout $name
  fi
  if [ ! -f $O/$name/meta.json ]; then
    local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2,t2h'); print(len(r))" $CW); local ep=$(python3 -c "print($STEPS*512/($n*0.95))")
    :  # keep $name.tmp: the learner resumes from its ckpt.pt
    $PY python/minions_lattice_learner.py --data $CW --t2-sub t2,t2h --teacher $G --out $O/$name.tmp --epochs $ep --seed 8401 \
      --norm $2 $LEARN $3 >> $O/$name.train.log 2>&1 && mv $O/$name.tmp $O/$name
    log "distill $name (--norm $2 $3): exit $? ($n records, $STEPS steps; $(grep '^step' $O/$name.train.log | tail -1 | cut -c1-120))"
    [ -f $O/$name/meta.json ] || { log "$name failed: $(tail -1 $O/$name.train.log | cut -c1-200)"; return; }
    holdout $name
  fi
}
distill S fixscale "--bn-recal 0"; match S_vs_Rb $O/S $O/Rb 6502
distill O onenorm "--bn-recal 200 --bn-recal-sub t2b"; match O_vs_Rb $O/O $O/Rb 6503
distill F fixup "--bn-recal 0"; match F_vs_Rb $O/F $O/Rb 6504
log "vnorm done"
