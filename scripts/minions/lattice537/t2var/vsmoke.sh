#!/bin/bash
# Smoke test of the tier-2 variant records (2026-10-27): a short lattice-gen with --rooted-n 1024 --rooted-keep 512
# --rank-visits 800 on gen1365 (control flags), then every variant dir must hold chunks (t2r with .rank side files),
# and 30 learner steps with --rank-head --cdf2 on t2r must run.
cd /home/matir/playground
while pgrep -x ktest.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/t2var; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt; PY=python/.venv/bin/python
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
rm -rf "${O:?}/smoke"; cp $D/openings.bin $O/smoke.pool.bin
timeout 1500 $BIN lattice-gen --out $O/smoke --onnx $G --secs 60 --start-turn-mean 10 --seed 77 --pool $O/smoke.pool.bin --n1 800 --n2 20 \
  --target-t1 600 --rooted-frac 1.0 --rooted-per-t1 0.5 --rooted-secs 0 --rooted-n 1024 --rooted-budget 32000 --rooted-keep 512 --rank-visits 800 \
  --lview --value-prior-tau 100 $GEN_FLAGS > $O/smoke.log 2>&1
echo "$(date +%H:%M) smoke gen exit $?: $(grep 'tier-2 phase' $O/smoke.log | grep searched | tail -1)" >> $R
ok=1
for sub in t2 t2x t2y t2r t2c t2xc t2yc; do
  n=$(ls $O/smoke/$sub/chunk_*.bin 2>/dev/null | wc -l); echo "  $sub chunks $n" >> $R; [ $n -gt 0 ] || ok=0
done
nr=$(ls $O/smoke/t2r/chunk_*.rank 2>/dev/null | wc -l); echo "  t2r rank files $nr" >> $R; [ $nr -gt 0 ] || ok=0
$PY scripts/minions/lattice537/xchain/t2stats.py $O/smoke 2>/dev/null | grep -v Warn >> $R
if [ $ok = 1 ]; then
  $PY python/minions_lattice_learner.py --data $O/smoke --t2-sub t2r --t1 $G/net.pt --init $G/t2.pt --out $O/smoke_learn --epochs 0.5 \
    --seed 1 --lview --t1-node --energy-weight 0 --cdf2 --rank-head --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce \
    --freeze-bn --bn-recal 0 --freeze-trunk --t1-weight 0 --prior-weight 0 --value-weight 0 --cdf-eval-every 10 > $O/smoke_learn.log 2>&1
  echo "  learner exit $?: $(grep -E 'rank targets|^step' $O/smoke_learn.log | tail -2 | tr '\n' ' ')" >> $R
  [ -f $O/smoke_learn/rank.pt ] || ok=0
fi
[ $ok = 1 ] && touch $O/smoke.ok
echo "$(date +%H:%M) smoke $([ $ok = 1 ] && echo OK || echo FAILED)" >> $R
