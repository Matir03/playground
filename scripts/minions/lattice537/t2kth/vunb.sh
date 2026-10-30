#!/bin/bash
# Unbiased tier-2 kid truth (2026-10-29, user): does the k-th best CDF head rank a cell's kids better than today's
# prior once every kid gets the same search? Records from fresh gen1365 positions with --rooted-min 16 --rooted-n 0
# (each live kid of the record's node starts 16 descents of its own, no prior-guided descents from the node) and
# --kth-own (a kid's turns only from its own descents); t2d/ ranks them by tier-1 CDF location (k-th best). No
# training: a CPU dump (lr 0, gen1365's tier 2 + the fitb kth head) on every other record, then kth_select.py.
# Then the T / Tc / R TensorRT timing, then the norm study resumes (F from its checkpoint).
cd /home/matir/playground
WATCH=vunb.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2kth; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
PY=python/.venv/bin/python
log() { echo "$(date +%H:%M) $*" >> $R; }
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
gen() {  # gen <name> <seed> <target-t1>
  [ -f $O/$1/DONE ] && return
  rm -rf "${O:?}/$1"; cp $D/openings.bin $O/$1.pool.bin
  $BIN lattice-gen --out $O/$1 --onnx $G --secs 0 --start-turn-mean 10 --seed $2 --pool $O/$1.pool.bin --n1 800 --n2 20 \
    --target-t1 $3 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 0 --rooted-min 16 --rooted-budget 16000 \
    --kth-cdf $O/cdfnet/cdf.bin --kth-own --lview --value-prior-tau 100 $GEN_FLAGS > $O/$1.log 2>&1 && touch $O/$1/DONE
  log "gen $1 exit $?: $(grep 'tier-2 phase' $O/$1.log | grep searched | tail -1)"
}
gen usmoke 6120 60
[ -f $O/usmoke/DONE ] || { log "vunb: smoke failed, stopping"; exit 1; }
gen u1 6121 4000
DUMP="--t2-sub t2d --t1 $G/net.pt --init $O/fitb/t2.pt --lview --t1-node --energy-weight 0 --cdf2 --cdf2-kind kth --t1-arch pos:96x8 --arch 96x6 --lr 0 --value-loss bce --freeze-bn --bn-recal 0 --freeze-trunk --t1-weight 0 --prior-weight 0 --value-weight 0 --cdf-eval-every 1000"
if [ ! -f $O/u1_kid.npz ]; then
  CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $O/u1 $DUMP --out $O/u1_dump.tmp --epochs 0 --seed 8302 --holdout-every 2 --kth-dump $O/u1_kid.npz > $O/u1_dump.log 2>&1
  log "u1 dump exit $?: $(grep 'kth dump' $O/u1_dump.log)"
fi
echo "--- UNBIASED kid truth (16 own descents per kid, k = 1 of t2d)" >> $R
$PY $S/t2kth/kth_select.py $O/u1_kid.npz >> $R 2>&1
log "vunb done"
setsid nohup $S/vit/vtrt.sh < /dev/null > /dev/null 2>&1 &
