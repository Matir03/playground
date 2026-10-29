#!/bin/bash
# The transformer student, after vit.sh (2026-10-28: its first distill OOMed at step 0 under the 0.7 VRAM cap --
# attention kept 49x49 maps for backward). Now fused attention in training (explicit ops still exported) and
# --vram-frac 0.85 (alone on the GPU). Same distillation as R (gen1365 teacher, c1-c16, 6000 steps); then holdout,
# TensorRT smoke, throughput ABBA vs R, matches T vs R and T vs gen1365.
cd /home/matir/playground
# 2026-10-28 12:23: still OOM at batch 256 -- the energy loss runs tier 2 over chunks of up to 2048 children (100k
# tokens; transformer blocks keep ~6x a conv block's activations per token) -> energy chunks of 512 (256 at half
# batch); chunks back-propagate separately, so the loss is the same. Queued after vord.sh.
while pgrep -x vit.sh > /dev/null || pgrep -x vord.sh > /dev/null || pgrep -x t2r.sh > /dev/null || pgrep -x vfull.sh > /dev/null || pgrep -x sweep.sh > /dev/null || pgrep -x vpol.sh > /dev/null || pgrep -x vkth.sh > /dev/null; do sleep 30; done
WATCH=vitT.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/vit; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
PY=python/.venv/bin/python; A=$D/chainexp
log() { echo "$(date +%H:%M) $*" >> $R; }
CW=$(for k in $(seq 1 16); do [ -d $A/data/c$k ] && echo -n "$A/data/c$k "; done)
STEPS=${STEPS:-6000}
if [ ! -f $O/T/meta.json ]; then
  # (no rm of T.tmp: the learner resumes from T.tmp/ckpt.pt)
  n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2,t2h'); print(len(r))" $CW); ep=$(python3 -c "print($STEPS*512/($n*0.95))")
  # Full batches first; on failure (OOM) half batches with twice the steps (same samples).
  for B in 512 256; do
    ep2=$(python3 -c "print($ep * 1.0)")
    :  # keep T.tmp: the learner resumes from its ckpt.pt (a different batch size starts fresh)
    $PY python/minions_lattice_learner.py --data $CW --t2-sub t2,t2h --teacher $G --out $O/T.tmp --epochs $ep2 --seed 8401 --vram-frac 0.85 \
      --batch $B --t1-batch $((B / 2)) --energy-batch $((B / 8)) --energy-chunk-kids $B \
      --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8:tf4 --arch 96x6:tf4 --lr 3e-4 > $O/T.train.log 2>&1 \
      && mv $O/T.tmp $O/T
    log "distill T (retry, batch $B): exit $? ($n records, $STEPS-step sample budget; $(grep '^step' $O/T.train.log | tail -1 | cut -c1-120))"
    [ -f $O/T/meta.json ] && break
    grep -q "OutOfMemoryError" $O/T.train.log || break
  done
  [ -f $O/T/meta.json ] || { log "T failed: $(tail -1 $O/T.train.log | cut -c1-200)"; exit 1; }
  CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $A/data/bn8 --t1-arch pos:96x8:tf4 --arch 96x6:tf4 --t1 $O/T/net.pt \
    --init $O/T/t2.pt --out $O/T.holdout --epochs 0.0001 --seed 1 --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf \
    --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 > $O/T.holdout.log 2>&1
  log "holdout T on bn8: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node','t1_root_bce_excess')))" $O/T.holdout/meta.json 2>&1 | tail -1)"
fi
OPEN="--openings $D/openings_even256.bin --even-bid"; QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100"
$BIN steps-match --a "$QP:$O/T" --b "$QP:$O/R" --pairs 2 --n1 100 --threads 4 --seed 1 $OPEN > $O/T.smoke.log 2>&1
log "T TensorRT smoke: $(grep '^A score' $O/T.smoke.log || tail -2 $O/T.smoke.log)"
grep -q '^A score' $O/T.smoke.log || exit 1
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 30 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf"
speed() {  # speed <tag> <net>
  rm -rf "${O:?}/speed_$1"; cp $D/openings.bin $O/speed_$1.pool.bin
  $BIN lattice-gen --out $O/speed_$1 --onnx $2 --secs 150 --start-turn-mean 10 --seed 4711 --pool $O/speed_$1.pool.bin --n1 800 --n2 20 \
    --rooted-frac 0 --lview --value-prior-tau 100 $GEN_FLAGS > $O/speed_$1.log 2>&1
  log "speed $1: $(grep -E '^ *[0-9]+s: games' $O/speed_$1.log | tail -1 | grep -oE 'turns [0-9]+|expansions [0-9.]+/s|values [0-9.]+/s' | tr '\n' ' ')"
  rm -rf "${O:?}/speed_$1"
}
speed T1b $O/T; speed R1b $O/R; speed R2b $O/R; speed T2b $O/T
match() {  # name a b seed
  [ -f $O/$1.done ] && return
  [ -f $2/meta.json ] && [ -f $3/meta.json ] || { log "$1: missing net"; return; }
  python3 $S/chunked_match.py $BIN steps-match --a "$QP:$2" --b "$QP:$3" --pairs 64 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)"
}
match T_vs_R $O/T $O/R 6401
match T_vs_1365 $O/T $G 6402
log "vitT done"
