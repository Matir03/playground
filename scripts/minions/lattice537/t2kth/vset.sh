#!/bin/bash
# Set-level tier-2 test (2026-10-30, user): records like vunb.sh (16 own descents per kid) that also keep each kid's
# descents' turn locations in arrival order (t2e/); CPU dump + kth_set.py replays allocation policies over n descents
# (in the background). Then the T self-play diagnosis (T with / without CUDA graphs, Tc, R; 150 s each, warm
# caches), then the norm study resumes.
cd /home/matir/playground
WATCH=vset.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2kth; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
PY=python/.venv/bin/python
log() { echo "$(date +%H:%M) $*" >> $R; }
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
if [ ! -f $O/s1/DONE ]; then
  rm -rf "${O:?}/s1"; cp $D/openings.bin $O/s1.pool.bin
  $BIN lattice-gen --out $O/s1 --onnx $G --secs 0 --start-turn-mean 10 --seed 6131 --pool $O/s1.pool.bin --n1 800 --n2 20 \
    --target-t1 4000 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 0 --rooted-min 16 --rooted-budget 16000 \
    --kth-cdf $O/cdfnet/cdf.bin --kth-own --lview --value-prior-tau 100 $GEN_FLAGS > $O/s1.log 2>&1 && touch $O/s1/DONE
  log "gen s1 exit $?: $(grep 'tier-2 phase' $O/s1.log | grep searched | tail -1)"
fi
DUMP="--t2-sub t2e --t1 $G/net.pt --init $O/fitb/t2.pt --lview --t1-node --energy-weight 0 --cdf2 --cdf2-kind kth --t1-arch pos:96x8 --arch 96x6 --lr 0 --value-loss bce --freeze-bn --bn-recal 0 --freeze-trunk --t1-weight 0 --prior-weight 0 --value-weight 0 --cdf-eval-every 1000"
( CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $O/s1 $DUMP --out $O/s1_dump.tmp --epochs 0 --seed 8302 --holdout-every 2 --kth-dump $O/s1_kid.npz > $O/s1_dump.log 2>&1
  log "s1 dump exit $?: $(grep 'kth dump' $O/s1_dump.log)"
  echo "--- SET-LEVEL replay (kth_set.py on s1: 16 own descents per kid, in arrival order)" >> $R
  nice -n 19 $PY $S/t2kth/kth_set.py $O/s1_kid.npz >> $R 2>&1
  log "kth_set done" ) &
DP=$!
# T self-play diagnosis
V=$D/vit; VR=$V/results.txt
DG="--workers 16 --games 16 --inflight 8 --ramp-secs 30 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf"
diag() {  # diag <tag> <net> <extra flags>
  rm -rf "${V:?}/diag_$1"; cp $D/openings.bin $V/diag_$1.pool.bin
  $V/minions-engine lattice-gen --out $V/diag_$1 --onnx $2 --secs 150 --start-turn-mean 10 --seed 4711 --pool $V/diag_$1.pool.bin --n1 800 --n2 20 \
    --rooted-frac 0 --lview --value-prior-tau 100 $DG $3 > $V/diag_$1.log 2>&1
  echo "$(date +%H:%M) diag $1: $(grep -E '^ *[0-9]+s: games' $V/diag_$1.log | tail -1 | grep -oE 'turns [0-9]+|expansions [0-9]+/s|values [0-9]+/s' | tr '\n' ' ') | $(grep 'lattice runner' $V/diag_$1.log | tail -1 | sed 's/^ *//' | cut -c1-150)" >> $VR
  rm -rf "${V:?}/diag_$1"
}
echo "$(date +%H:%M) --- T self-play diagnosis (150 s each)" >> $VR
diag Rcg $V/R --cuda-graph; diag Tcg $V/T --cuda-graph; diag Tplain $V/T ""; diag Tccg $V/Tc --cuda-graph; diag Rplain $V/R ""
echo "$(date +%H:%M) T diagnosis done" >> $VR
setsid nohup $S/norm/vnorm.sh < /dev/null > /dev/null 2>&1 &
wait $DP  # only the replay (never a bare wait: keepdisplay is a background job too)
