#!/bin/bash
# k-th BEST CDFs (2026-10-29, user): as vkth.sh, but each kid's targets are its turns ranked by their tier-1 CDF location
# (the k-th best of all turns found through it, k = 1..8; t2d/), not by birth. Two fresh gen1365 generations write both
# (t2c births, t2d best); the kth head (location a + b log k, log-scale c + d log k) is fitted on t2d, frozen nets.
cd /home/matir/playground
while pgrep -x vitT.sh > /dev/null; do sleep 30; done
WATCH=vkthb.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2kth; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
PY=python/.venv/bin/python
log() { echo "$(date +%H:%M) $*" >> $R; }
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
gen() {  # gen <name> <seed> <target-t1>
  [ -f $O/$1/DONE ] && return
  rm -rf "${O:?}/$1"; cp $D/openings.bin $O/$1.pool.bin
  $BIN lattice-gen --out $O/$1 --onnx $G --secs 0 --start-turn-mean 10 --seed $2 --pool $O/$1.pool.bin --n1 800 --n2 20 \
    --target-t1 $3 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000 \
    --kth-cdf $O/cdfnet/cdf.bin --lview --value-prior-tau 100 $GEN_FLAGS > $O/$1.log 2>&1 && touch $O/$1/DONE
  log "gen $1 exit $?: $(grep 'tier-2 phase' $O/$1.log | grep searched | tail -1)"
}
gen b1 6113 9000; gen b2 6114 9000
FIT="--t2-sub t2d --t1 $G/net.pt --init $G/t2.pt --lview --t1-node --energy-weight 0 --cdf2 --cdf2-kind kth --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --freeze-bn --bn-recal 0 --freeze-trunk --t1-weight 0 --prior-weight 0 --value-weight 0 --cdf-eval-every 20"
if [ ! -f $O/fitb/cdf2_kth.pt ]; then
  $PY python/minions_lattice_learner.py --data $O/b1 $O/b2 $FIT --out $O/fitb.tmp --epochs 8 --seed 8302 --kth-dump $O/fitb.npz > $O/fitb.log 2>&1 && mv $O/fitb.tmp $O/fitb
  log "fit k-th BEST exit $?: $(grep -E 'k-th birth targets|cdf2 head: best' $O/fitb.log | tr '\n' ' ')"
fi
echo "--- k-th BEST (t2d): k = rank by CDF location among the kid's turns" >> $R
$PY $S/t2kth/kth_dist.py $O/fitb.npz >> $R 2>&1
log "vkthb done"
