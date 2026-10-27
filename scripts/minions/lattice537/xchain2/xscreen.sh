#!/bin/bash
# Which loss breaks the tier-2 prior on large-tree data (2026-10-26)? xchain2 round 1 (with harvested prior targets)
# degraded unseen (bn8) prior excess exactly as xchain did without them (0.349 vs 0.352; gen1365 0.240), so the prior
# targets are not the cause. Retrains of round 1 on xchain2/data/x1 from gen1365 (xchain2's recipe, 268 steps), each
# with one change, screened by the CPU held-out pass on bn8:
#   A --value-weight 0   B --energy-weight 0   C --t2-sub t2 (no harvested tier-2 records)   D --freeze-trunk
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/xchain2/screen; PY=python/.venv/bin/python; X=$D/xchain2/data/x1; G=$D/nets/gen1365
R=$O/results.txt; mkdir -p $O
log() { echo "$(date +%H:%M) $*" >> $R; }
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --cdf2 --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8"
holdout() {
  CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $D/chainexp/data/bn8 --t1 $1/net.pt --init $1/t2.pt \
    --out $1.holdout --epochs 0.0001 --seed 1 --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 \
    --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 > $1.holdout.log 2>&1
  log "holdout $(basename $1) on bn8: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node','energy_excess','t1_root_bce_excess')))" $1.holdout/meta.json 2>&1 | tail -1)"
}
run() {  # run <name> <sub> <extra...>
  local name=$1 sub=$2; shift 2
  [ -f $O/$name/meta.json ] || {
    local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2([sys.argv[1]], sub=sys.argv[2]); print(len(r))" $X $sub); local ep=$(python3 -c "print(268*512/($n*0.95))")
    $PY python/minions_lattice_learner.py --data $X --t1 $G/net.pt --init $G/t2.pt --out $O/$name.tmp --epochs $ep --seed 8001 \
      $LEARN --t2-sub $sub "$@" > $O/$name.train.log 2>&1 && mv $O/$name.tmp $O/$name
    log "train $name ($sub $*): exit $? ($n records)"; }
  [ -f $O/$name.holdout/meta.json ] || holdout $O/$name &
}
log "holdout reference: gen1365 prior_excess 0.2402 value 0.5404 node 0.5746 energy_excess 0.8830; xchain2 K1 0.3490 / N1 0.3458"
run A t2,t2h --value-weight 0
run B t2,t2h --energy-weight 0
run C t2
run D t2,t2h --freeze-trunk
wait
log "xscreen done"
