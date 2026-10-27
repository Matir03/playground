#!/bin/bash
# Can large trees train the tier-2 prior well (2026-10-26, user)? Round-1 retrains from gen1365, tier 2 only
# (--freeze-trunk --t1-weight 0, BN fixed), 134 steps, then 32 pairs vs gen1365 (plain specs) + held-out on bn8:
#   P0 control data only (c15+c16)                  -- the recipe's baseline
#   P4 x1, harvested targets as is                  -- the isolated harm
#   P1 x1, harvested visit targets ^ (1/3), cells with >= 2 visited kids
#   P2 x1, harvested prior = softmax(searched kid value / 0.03), cells with >= 2 valued kids
#   P3 c15+c16 + x1 (25% of each batch harvested), targets as is   -- large trees as a supplement
cd /home/matir/playground
while pgrep -x t2vp2.sh > /dev/null || pgrep -x bsnw12_xy.sh > /dev/null; do sleep 30; done
WATCH=pscreen.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/xchain2/pscreen; PY=python/.venv/bin/python; G=$D/nets/gen1365
X=$D/xchain2/data/x1; C="$D/chainexp/data/c15 $D/chainexp/data/c16"
R=$O/results.txt; mkdir -p $O
log() { echo "$(date +%H:%M) $*" >> $R; }
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 --freeze-trunk --t1-weight 0"
run() {  # run <name> "<data dirs>" <extra...>
  local name=$1 data=$2; shift 2
  if [ ! -f $O/$name/meta.json ]; then
    local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2,t2h'); print(len(r))" $data); local ep=$(python3 -c "print(134*512/($n*0.95))")
    $PY python/minions_lattice_learner.py --data $data --t2-sub t2,t2h --t1 $G/net.pt --init $G/t2.pt --out $O/$name.tmp --epochs $ep \
      --seed 8101 $LEARN "$@" > $O/$name.train.log 2>&1 && mv $O/$name.tmp $O/$name
    log "train $name ($*): exit $? ($n records)"
  fi
  [ -f $O/$name/meta.json ] || return
  [ -f $O/$name.holdout/meta.json ] || ( CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $D/chainexp/data/bn8 \
      --t1 $O/$name/net.pt --init $O/$name/t2.pt --out $O/$name.holdout --epochs 0.0001 --seed 1 --lview --t1-node --energy-weight 0.2 \
      --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 \
      > $O/$name.holdout.log 2>&1; log "holdout $name on bn8: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node')))" $O/$name.holdout/meta.json 2>&1 | tail -1)" ) < /dev/null > /dev/null 2>&1 &
  if [ ! -f $O/$name.done ]; then
    python3 $S/chunked_match.py $D/t2vp/minions-engine steps-match --a pw=16/0.5:t1x=bp=inf:vprior=100:$O/$name \
      --b pw=16/0.5:t1x=bp=inf:vprior=100:$G --pairs 32 --n1 800 --threads 32 --seed 4851 --opening-turns 2 --even-bid \
      --game-log $O/$name.jsonl > $O/$name.log 2>&1 && touch $O/$name.done
    log "match $name vs gen1365: $(grep '^A score' $O/$name.log || tail -1 $O/$name.log)"
  fi
}
log "reference: gen1365 bn8 prior_excess 0.2402 value 0.5404 node 0.5746"
run P0 "$C"
run P4 "$X"
run P1 "$X" --t2h-prior-temp 3
run P2 "$X" --t2h-prior-q 0.03 --min-prior-share 0.03
run P3 "$C $X" --t2h-share 0.25
wait $(jobs -p | grep -v "^$(pgrep -n -x keepdisplay.sh)$") 2>/dev/null  # NOT a bare wait: keepdisplay waits for us (2026-10-27 deadlock)
log "pscreen done"
