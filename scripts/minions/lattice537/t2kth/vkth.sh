#!/bin/bash
# k-th birth CDFs (2026-10-28, user): not search-informed. Per tier-2 kid, the distribution of the k-th turn found
# through it, trained by KL against that turn's own tier-1 CDF (gen1365's --cdf head, logit-normal summary: median and
# half the 16..84% logit range; root mover's side). Head: --cdf2-kind kth (location a + b log k, log-scale c + d log k
# per kid, detached on tier-2 features). Data: two control-recipe gen1365 generations (no rank pass) with --kth-cdf
# (t2c/: t2's records plus .kth side files, first 8 births per kid). Fit: frozen nets, 8 epochs, early stopping; dump
# the held-out kids; kth_dist.py shows the distributions. Later (user): tier-2 search by "greedy k-th value": the kid
# with max P(next birth >= v*), v* from tier 1.
cd /home/matir/playground
while pgrep -x vpol.sh > /dev/null; do sleep 30; done
WATCH=vkth.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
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
FIT="--t2-sub t2c --t1 $G/net.pt --init $G/t2.pt --lview --t1-node --energy-weight 0 --cdf2 --cdf2-kind kth --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --freeze-bn --bn-recal 0 --freeze-trunk --t1-weight 0 --prior-weight 0 --value-weight 0 --cdf-eval-every 20"
if [ ! -f $O/smoke.ok ]; then
  gen smoke 6100 150
  $PY python/minions_lattice_learner.py --data $O/smoke $FIT --out $O/smoke_fit --epochs 1 --seed 1 --kth-dump $O/smoke_fit.npz > $O/smoke_fit.log 2>&1
  log "smoke: $(grep -E 'k-th birth targets|kth dump|Error' $O/smoke_fit.log | tr '\n' ' ' | cut -c1-300)"
  [ -f $O/smoke_fit.npz ] && $PY $S/t2kth/kth_dist.py $O/smoke_fit.npz >> $R 2>&1 && touch $O/smoke.ok || { log "smoke FAILED"; exit 1; }
fi
gen g1 6111 9000; gen g2 6112 9000
if [ ! -f $O/fit/cdf2_kth.pt ]; then
  $PY python/minions_lattice_learner.py --data $O/g1 $O/g2 $FIT --out $O/fit.tmp --epochs 8 --seed 8301 --kth-dump $O/fit.npz > $O/fit.log 2>&1 && mv $O/fit.tmp $O/fit
  log "fit exit $?: $(grep -E 'k-th birth targets|cdf2 head: best' $O/fit.log | tr '\n' ' ')"
fi
$PY $S/t2kth/kth_dist.py $O/fit.npz >> $R 2>&1
log "vkth done"
