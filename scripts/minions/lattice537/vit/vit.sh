#!/bin/bash
# Transformer vs ResNet (2026-10-28, user: KataGo moved to transformers in 2026 -- cells as tokens, RoPE, gated FFN,
# no batch statistics -- matching its ResNets at ~1/3 the compute; target board 10x10; a full ViT is in the cards).
# Both students distilled FROM SCRATCH from gen1365 (learner --teacher: tier-2 targets = gen1365's outputs on the same
# nodes, tier 1 = its tier-1 value) on the control chain's 16 generations, same steps:
#   T  trunk pos:96x8:tf4 + tier 2 96x6:tf4 (TfBlock: RMSNorm, 4-head attention with axial 2D RoPE, SwiGLU)
#   R  trunk pos:96x8 + tier 2 96x6 (our ResNet), the control for what distillation alone costs
# Then: held-out losses on unseen bn8 (real targets), a TensorRT smoke + throughput (lattice-gen self-play, ABBA), and
# matches (qprp2 search, 128 balanced-opening games): T vs R, T vs gen1365, R vs gen1365.
cd /home/matir/playground
while pgrep -x vgen2.sh > /dev/null || pgrep -x vgen.sh > /dev/null || pgrep -x arch.sh > /dev/null || pgrep -x t2fb2.sh > /dev/null || pgrep -x t2q.sh > /dev/null \
  || pgrep -x t2fb.sh > /dev/null || pgrep -x vsmoke.sh > /dev/null; do sleep 30; done
WATCH=vit.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/vit; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
PY=python/.venv/bin/python; A=$D/chainexp
log() { echo "$(date +%H:%M) $*" >> $R; }
CW=$(for k in $(seq 1 16); do [ -d $A/data/c$k ] && echo -n "$A/data/c$k "; done)
STEPS=${STEPS:-6000}
distill() {  # distill <name> <t1 arch> <t2 arch>
  local name=$1
  [ -f $O/$name/meta.json ] && return
  local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2,t2h'); print(len(r))" $CW); local ep=$(python3 -c "print($STEPS*512/($n*0.95))")
  $PY python/minions_lattice_learner.py --data $CW --t2-sub t2,t2h --teacher $G --out $O/$name.tmp --epochs $ep --seed 8401 \
    --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch $2 --arch $3 --lr 3e-4 > $O/$name.train.log 2>&1 \
    && mv $O/$name.tmp $O/$name
  log "distill $name ($2 / $3): exit $? ($n records, $STEPS steps; $(grep '^step' $O/$name.train.log | tail -1 | cut -c1-120))"
  CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $A/data/bn8 --t1-arch $2 --arch $3 --t1 $O/$name/net.pt --init $O/$name/t2.pt \
    --out $O/$name.holdout --epochs 0.0001 --seed 1 --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf \
    --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 > $O/$name.holdout.log 2>&1
  log "holdout $name on bn8: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node','t1_root_bce_excess')))" $O/$name.holdout/meta.json 2>&1 | tail -1)"
}
distill T pos:96x8:tf4 96x6:tf4
distill R pos:96x8 96x6
log "reference holdout gen1365 on bn8: prior_excess 0.2402 value 0.5404 node 0.5746 t1_root_bce_excess 0.0274"
OPEN="--openings $D/openings_even256.bin --even-bid"; QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100"
$BIN steps-match --a "$QP:$O/T" --b "$QP:$O/R" --pairs 2 --n1 100 --threads 4 --seed 1 $OPEN > $O/T.smoke.log 2>&1
log "T TensorRT smoke: $(grep '^A score' $O/T.smoke.log || tail -2 $O/T.smoke.log)"
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 30 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf"
speed() {  # speed <tag> <net>
  rm -rf "${O:?}/speed_$1"; cp $D/openings.bin $O/speed_$1.pool.bin
  $BIN lattice-gen --out $O/speed_$1 --onnx $2 --secs 150 --start-turn-mean 10 --seed 4711 --pool $O/speed_$1.pool.bin --n1 800 --n2 20 \
    --rooted-frac 0 --lview --value-prior-tau 100 $GEN_FLAGS > $O/speed_$1.log 2>&1
  log "speed $1: $(grep -E '^ *[0-9]+s: games' $O/speed_$1.log | tail -1 | grep -oE 'turns [0-9]+|expansions [0-9.]+/s|values [0-9.]+/s' | tr '\n' ' ')"
  rm -rf "${O:?}/speed_$1"
}
speed T1 $O/T; speed R1 $O/R; speed R2 $O/R; speed T2 $O/T
match() {  # name a b seed
  [ -f $O/$1.done ] && return
  [ -f $2/meta.json ] && [ -f $3/meta.json ] || { log "$1: missing net"; return; }
  python3 $S/chunked_match.py $BIN steps-match --a "$QP:$2" --b "$QP:$3" --pairs 64 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)"
}
match T_vs_R $O/T $O/R 6401
match T_vs_1365 $O/T $G 6402
match R_vs_1365 $O/R $G 6403
log "vit done"
